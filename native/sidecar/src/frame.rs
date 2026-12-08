//! Message framing on both pipes: a 4-byte little-endian payload length, then
//! that many bytes of UTF-8 JSON.

use std::io::{self, Read, Write};

/// Largest payload accepted in either direction. A request is one prompt draft
/// at most, so anything larger is a corrupt stream rather than a real message.
pub const MAX_FRAME: usize = 16 * 1024 * 1024;

/// Reads one frame's payload; `Ok(None)` on a clean end of stream between
/// frames. An end of stream inside a frame is an error.
pub fn read_frame(input: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut header = [0u8; 4];
    let mut filled = 0;
    while filled < header.len() {
        match input.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "stream ended inside a frame header",
                ));
            }
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    let length = u32::from_le_bytes(header) as usize;
    if length > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame of {length} bytes exceeds {MAX_FRAME}"),
        ));
    }
    let mut payload = vec![0u8; length];
    input.read_exact(&mut payload)?;
    Ok(Some(payload))
}

/// Writes one frame and flushes, so the reader never waits on buffering.
pub fn write_frame(output: &mut impl Write, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("frame of {} bytes exceeds {MAX_FRAME}", payload.len()),
        ));
    }
    let length = u32::try_from(payload.len()).expect("MAX_FRAME fits in u32");
    output.write_all(&length.to_le_bytes())?;
    output.write_all(payload)?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_several_frames() {
        let mut wire = Vec::new();
        write_frame(&mut wire, br#"{"id":1}"#).unwrap();
        write_frame(&mut wire, b"").unwrap();
        write_frame(&mut wire, "{\"t\":\"ti\u{1ebf}ng\"}".as_bytes()).unwrap();
        let mut reader = wire.as_slice();
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), br#"{"id":1}"#);
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"");
        assert_eq!(
            read_frame(&mut reader).unwrap().unwrap(),
            "{\"t\":\"ti\u{1ebf}ng\"}".as_bytes()
        );
        assert!(read_frame(&mut reader).unwrap().is_none());
    }

    #[test]
    fn header_is_little_endian() {
        let mut wire = Vec::new();
        write_frame(&mut wire, &[b'x'; 258]).unwrap();
        assert_eq!(&wire[..4], &[2, 1, 0, 0]);
    }

    #[test]
    fn truncated_frames_are_errors() {
        assert!(read_frame(&mut [5u8, 0].as_slice()).is_err());
        assert!(read_frame(&mut [5u8, 0, 0, 0, b'a'].as_slice()).is_err());
    }

    #[test]
    fn oversized_frames_are_refused() {
        let header = u32::try_from(MAX_FRAME + 1).unwrap().to_le_bytes();
        assert!(read_frame(&mut header.as_slice()).is_err());
    }

    /// A pipe hands bytes over in arbitrary pieces.
    struct Trickle<'a>(&'a [u8]);
    impl Read for Trickle<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let Some((&first, rest)) = self.0.split_first() else {
                return Ok(0);
            };
            if buf.is_empty() {
                return Ok(0);
            }
            buf[0] = first;
            self.0 = rest;
            Ok(1)
        }
    }

    #[test]
    fn reassembles_byte_at_a_time_input() {
        let mut wire = Vec::new();
        write_frame(&mut wire, b"{\"op\":\"health\"}").unwrap();
        let mut reader = Trickle(&wire);
        assert_eq!(
            read_frame(&mut reader).unwrap().unwrap(),
            b"{\"op\":\"health\"}"
        );
        assert!(read_frame(&mut reader).unwrap().is_none());
    }
}
