//! Immutable, content-addressed transformed CPU weights. Published files are
//! never reopened for writing, replaced, or deleted here. A failed optimization
//! (including an invalid existing file) always leaves the owned loader usable.
//!
//! Like the source model, the cache directory must be trusted: another program
//! must not modify/truncate a file while it is mapped. Read-only mmap does not
//! protect against an external writer. This is a disposable cache, not user state.
use std::{
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    marker::PhantomData,
    ops::{Deref, Range},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, ensure};
use bytemuck::Pod;
use memmap2::Mmap;

// Bump both magic and filename version if ordering, types, alignment, transforms,
// or endian convention changes. f32 payloads use native little endian; all four
// supported targets (Windows/Linux x64/ARM64) are little endian.
const MAGIC: &[u8; 8] = b"NWQ8C001";
const HEADER: usize = 80; // magic | source key | payload digest | total length

#[derive(Clone)]
pub(super) struct Location {
    pub path: PathBuf,
    pub key: [u8; 32],
}

impl Location {
    /// Hash the open source handle, not a second pathname lookup. The config is
    /// included since the Q/K transformation depends on the attention shape.
    pub fn identify(source: &mut File, path: &Path, config: &[u8]) -> anyhow::Result<Self> {
        let mut hash = blake3::Hasher::new();
        hash.update(MAGIC);
        hash.update(&(config.len() as u64).to_le_bytes());
        hash.update(config);
        let mut buffer = [0; 64 * 1024];
        loop {
            let n = source.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
        }
        let key = *hash.finalize().as_bytes();
        Ok(Self {
            path: path.with_file_name(format!(
                ".next-word-weights-v1-{}.bin",
                blake3::Hash::from(key).to_hex()
            )),
            key,
        })
    }
}

/// A slice owns either its Vec or the entire read-only mapping. No self-borrow,
/// dangling pointers, mutable views, or per-engine copies of mapped weights.
pub(super) enum Buffer<T> {
    Owned(Vec<T>),
    Mapped {
        map: Arc<Mmap>,
        bytes: Range<usize>,
        _type: PhantomData<T>,
    },
}

impl<T> From<Vec<T>> for Buffer<T> {
    fn from(value: Vec<T>) -> Self {
        Self::Owned(value)
    }
}

impl<T: Pod> Deref for Buffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Self::Owned(values) => values,
            // Reader checked bounds and alignment before constructing this.
            Self::Mapped { map, bytes, .. } => bytemuck::cast_slice(&map[bytes.clone()]),
        }
    }
}

#[cfg(test)]
impl<T> Buffer<T> {
    pub fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }
}

pub(super) struct Reader {
    map: Arc<Mmap>,
    at: usize,
}

impl Reader {
    pub fn open(path: &Path, key: &[u8; 32], expected_payload: usize) -> anyhow::Result<Self> {
        ensure!(cfg!(target_endian = "little"), "cache needs little endian");
        // Reject directories, FIFOs/devices (which may block on open), and
        // symlinks before opening. The directory is trusted, so this is a
        // malformed-entry check, not protection against a hostile rename race.
        ensure!(
            std::fs::symlink_metadata(path)?.file_type().is_file(),
            "cache is not a regular file"
        );
        let file = File::open(path)?;
        let expected = HEADER
            .checked_add(expected_payload)
            .context("cache size overflow")?;
        ensure!(
            file.metadata()?.len() == expected as u64,
            "cache length mismatch"
        );
        // SAFETY: this module only publishes complete immutable files. The model
        // directory must not be mutated externally while engines are alive (see
        // module docs). The map is read-only and kept alive by each Buffer's Arc.
        let map = unsafe { Mmap::map(&file)? };
        ensure!(&map[..8] == MAGIC, "cache version mismatch");
        ensure!(&map[8..40] == key, "cache source mismatch");
        ensure!(
            u64::from_le_bytes(map[72..80].try_into()?) == expected as u64,
            "cache header length mismatch"
        );
        ensure!(
            blake3::hash(&map[HEADER..]).as_bytes() == &map[40..72],
            "cache checksum mismatch"
        );
        Ok(Self {
            map: Arc::new(map),
            at: HEADER,
        })
    }

    pub fn read<T: Pod>(&mut self, count: usize) -> anyhow::Result<Buffer<T>> {
        let size = count
            .checked_mul(size_of::<T>())
            .context("cache tensor size overflow")?;
        let end = self
            .at
            .checked_add(size)
            .context("cache tensor end overflow")?;
        let bytes = self.at..end;
        let slice = self
            .map
            .get(bytes.clone())
            .context("truncated cache tensor")?;
        bytemuck::try_cast_slice::<u8, T>(slice)
            .map_err(|e| anyhow::anyhow!("cache alignment: {e}"))?;
        self.at = end;
        Ok(Buffer::Mapped {
            map: self.map.clone(),
            bytes,
            _type: PhantomData,
        })
    }

    pub fn finish(self) -> anyhow::Result<()> {
        ensure!(self.at == self.map.len(), "extra cache tensors");
        Ok(())
    }
}

pub(super) struct Writer {
    out: BufWriter<File>,
    hash: blake3::Hasher,
    len: usize,
}

impl Writer {
    pub fn write<T: Pod>(&mut self, values: &[T]) -> anyhow::Result<()> {
        let bytes = bytemuck::cast_slice(values);
        self.out.write_all(bytes)?;
        self.hash.update(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

/// Exclusive temporary in the same directory, flush+sync, then atomic
/// no-clobber publication. A competing publisher wins without changing either
/// inode; an invalid existing target is deliberately left alone, never repaired
/// in-place. The temp file is cleaned on every normal error/losing race.
pub(super) fn publish(
    path: &Path,
    key: &[u8; 32],
    write: impl FnOnce(&mut Writer) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    ensure!(cfg!(target_endian = "little"), "cache needs little endian");
    let parent = path.parent().context("cache has no directory")?;
    let temp = tempfile::Builder::new()
        .prefix(".next-word-weights-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    let mut out = BufWriter::new(temp.reopen()?);
    out.write_all(&[0; HEADER])?;
    let mut writer = Writer {
        out,
        hash: blake3::Hasher::new(),
        len: HEADER,
    };
    write(&mut writer)?;
    writer.out.flush()?;
    writer.out.seek(SeekFrom::Start(0))?;
    writer.out.write_all(MAGIC)?;
    writer.out.write_all(key)?;
    writer.out.write_all(writer.hash.finalize().as_bytes())?;
    writer.out.write_all(&(writer.len as u64).to_le_bytes())?;
    writer.out.flush()?;
    writer.out.get_ref().sync_all()?;
    drop(writer);
    // persist_noclobber never overwrites a file, including on Windows. Readers
    // cannot observe the staging header or a partly-written payload.
    match temp.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Contract: readers see either no cache or a complete immutable winner.
    // Regression: writing at the final path or replacing it breaks this test.
    // Uniqueness: process races alone cannot deterministically inspect staging.
    // Seam: exercise the real streaming publisher with channel-controlled I/O.
    #[test]
    fn staging_is_invisible_and_a_losing_writer_cannot_replace_a_mapped_winner() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        let key = [7; 32];
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let staging_path = path.clone();
        let writer = std::thread::spawn(move || {
            publish(&staging_path, &key, |out| {
                out.write(&[1f32])?;
                ready_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                out.write(&[2f32])
            })
        });
        ready_rx.recv().unwrap();
        assert!(!path.exists(), "a partial cache is never published");
        publish(&path, &key, |out| out.write(&[9f32, 10f32])).unwrap();
        let mut input = Reader::open(&path, &key, 8).unwrap();
        let mapped: Buffer<f32> = input.read(2).unwrap();
        input.finish().unwrap();
        go_tx.send(()).unwrap();
        writer.join().unwrap().unwrap();
        assert_eq!(
            &*mapped,
            &[9f32, 10f32],
            "published mapping remains unchanged"
        );
        let mut fresh = Reader::open(&path, &key, 8).unwrap();
        assert_eq!(&*fresh.read::<f32>(2).unwrap(), &[9f32, 10f32]);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn failed_publication_cleans_staging_and_preserves_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        assert!(
            publish(&path, &[7; 32], |out| {
                out.write(&[1f32])?;
                anyhow::bail!("interrupted transform")
            })
            .is_err()
        );
        assert!(!path.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn mapped_tensor_extents_and_alignment_are_checked() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        publish(&path, &[7; 32], |out| out.write(&[1u8; 8])).unwrap();
        let mut input = Reader::open(&path, &[7; 32], 8).unwrap();
        assert!(input.read::<f32>(usize::MAX).is_err());
        assert!(input.read::<f32>(3).is_err());
        input.read::<u8>(1).unwrap();
        assert!(input.read::<f32>(1).is_err());
        assert!(input.finish().is_err(), "unconsumed bytes are rejected");
    }
    #[cfg(unix)]
    #[test]
    fn cache_symlinks_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("valid.bin");
        let link = dir.path().join("linked.bin");
        publish(&target, &[7; 32], |out| out.write(&[1f32, 2f32])).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(
            Reader::open(&link, &[7; 32], 8).is_err(),
            "do not follow cache symlinks"
        );
        assert!(
            Reader::open(&target, &[7; 32], 8).is_ok(),
            "the target itself remains valid"
        );
    }
}
