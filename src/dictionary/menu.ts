import { resolve } from "node:path";
import type { ExtensionContext, Theme } from "@earendil-works/pi-coding-agent";
import {
  matchesKey,
  stripTerminalSequences,
  truncateToWidth,
  visibleWidth,
  wrapTextWithAnsi,
} from "@earendil-works/pi-tui";
import {
  normalizeWord,
  totalUsage,
  wordUsage,
  type DictionaryState,
} from "./lexicon.ts";
import { ACCEPTANCE_WEIGHT, decay, lexical } from "./ranking.ts";
import type { PersonalDictionaryStore } from "./store.ts";

type Row = { word: string; score: number; uses: string };
type Action =
  | { kind: "close" | "search" | "import" | "export" }
  | { kind: "forget"; word: string };

const searchKey = (word: string) =>
  normalizeWord(word).toUpperCase().normalize("NFC");

function formatCount(count: number, unit: string, plural = unit + "s"): string {
  return `${count} ${count === 1 ? unit : plural}`;
}

function rankWords({ words, pairs }: DictionaryState, now: number): Row[] {
  const accepted = new Map<string, number>();
  for (const { word, acceptCount, updatedAt } of pairs)
    accepted.set(
      word,
      (accepted.get(word) ?? 0) +
        ACCEPTANCE_WEIGHT * decay(acceptCount, updatedAt, now),
    );
  return words
    .map((entry) => {
      const { word, promptCount, updatedAt } = entry;
      const { count, estimated } = wordUsage(entry);
      return {
        word,
        uses: `${estimated ? "~" : ""}${count}`,
        score: decay(promptCount, updatedAt, now) + (accepted.get(word) ?? 0),
      };
    })
    .sort((a, b) => b.score - a.score || lexical(a.word, b.word));
}

function frame(
  viewport: number,
  width: number,
  theme: Theme,
  lines: string[],
): string[] {
  const border = (text: string) => theme.fg("border", text);
  if (width < 8) return lines.map((line) => truncateToWidth(line, width));
  const edge = "─".repeat(width - 2);
  const left = " ".repeat(Math.floor((viewport - width) / 2));
  const right = " ".repeat(viewport - width - left.length);
  return [
    border("╭" + edge + "╮"),
    ...lines.map(
      (line) =>
        border("│") +
        " " +
        truncateToWidth(line, width - 4, "…", true) +
        " " +
        border("│"),
    ),
    border("╰" + edge + "╯"),
  ].map((line) => left + line + right);
}

function hints(
  theme: Theme,
  width: number,
  items: [key: string, label: string][],
): string[] {
  return wrapTextWithAnsi(
    items
      .map(
        ([key, label]) =>
          theme.fg("accent", key) + " " + theme.fg("muted", label),
      )
      .join("   "),
    width,
  );
}

function selectedCell(theme: Theme, text: string): string {
  const bold = theme.bold(text);
  const background = theme.getBgAnsi("selectedBg");
  return background && background !== "\x1b[49m"
    ? theme.bg("selectedBg", bold)
    : theme.inverse(bold);
}

async function confirmForget(
  ctx: ExtensionContext,
  word: string,
): Promise<boolean> {
  return ctx.ui.custom<boolean>(
    (tui, theme, _keys, done) => {
      let forget = false;
      return {
        render(viewport) {
          const width = Math.min(viewport, 84);
          const inner = Math.max(1, width - 4);
          const cancel = forget
            ? "  Cancel  "
            : selectedCell(theme, "› Cancel  ");
          const remove = theme.fg(
            "error",
            forget ? selectedCell(theme, "› Forget word  ") : "  Forget word  ",
          );
          return frame(viewport, width, theme, [
            theme.fg("warning", theme.bold("Forget learned word?")),
            ...wrapTextWithAnsi(theme.bold(word), inner),
            ...wrapTextWithAnsi("This removes its learned statistics.", inner),
            cancel + "  " + remove,
            ...hints(theme, inner, [
              ["←→", "Choose"],
              ["Enter", "Confirm"],
              ["Esc", "Cancel"],
            ]),
          ]);
        },
        invalidate() {},
        handleInput(data) {
          if (matchesKey(data, "escape")) return done(false);
          if (matchesKey(data, "enter") || data === "\n") return done(forget);
          if (
            matchesKey(data, "left") ||
            matchesKey(data, "up") ||
            matchesKey(data, "k")
          )
            forget = false;
          else if (
            matchesKey(data, "right") ||
            matchesKey(data, "down") ||
            matchesKey(data, "j")
          )
            forget = true;
          else return;
          tui.requestRender();
        },
      };
    },
    { overlay: true, overlayOptions: { width: "100%", anchor: "center" } },
  );
}

function gridLines(
  width: number,
  theme: Theme,
  page: Row[],
  cursor: number,
  columns: number,
): string[] {
  const gap = "  ";
  const cellWidth = Math.floor((width - gap.length * (columns - 1)) / columns);
  const countWidth = Math.min(
    Math.max(1, cellWidth - 4),
    Math.max(4, ...page.map(({ uses }) => uses.length)),
  );
  const wordWidth = Math.max(1, cellWidth - countWidth - 3);
  const cell = (word: string, uses: string, active = false, header = false) => {
    const label = truncateToWidth(word, wordWidth, "…", true);
    const count = truncateToWidth(uses, countWidth).padStart(countWidth);
    if (active) return selectedCell(theme, "› " + label + " " + count);
    return "  " + label + " " + theme.fg(header ? "accent" : "muted", count);
  };
  const lines = [
    Array.from({ length: columns }, () =>
      theme.fg("accent", cell("Word", "Uses", false, true)),
    ).join(gap),
  ];
  for (let index = 0; index < page.length; index += columns) {
    lines.push(
      page
        .slice(index, index + columns)
        .map(({ word, uses }, offset) =>
          cell(word, uses, index + offset === cursor),
        )
        .join(gap),
    );
  }
  return lines;
}

export async function manageDictionary(
  ctx: ExtensionContext,
  store: PersonalDictionaryStore,
  learning: boolean,
  onEdit: () => void,
): Promise<void> {
  const ui = ctx.ui;
  let state = await store.readPersonalDictionary();
  let rows = rankWords(state, Date.now());
  let cursor = 0;
  let top = 0;
  let filter = "";
  let notice = "";
  let noticeType: "success" | "warning" | "error" = "success";

  while (true) {
    const usage = totalUsage(state.words, state.archivedUsage);
    const total = `${usage.estimated ? "~" : ""}${formatCount(usage.count, "total use")}`;
    const query = searchKey(filter);
    const matches = query
      ? rows.filter(({ word }) => searchKey(word).includes(query))
      : rows;
    cursor = Math.max(0, Math.min(cursor, matches.length - 1));
    const action = await ui.custom<Action>(
      (tui, theme, _keys, done) => {
        let columns = 1;
        let pageSize = 1;
        return {
          render(viewport) {
            const width = viewport >= 10 ? viewport - 2 : viewport;
            const terminalRows = tui.terminal.rows;
            const editorRows = Math.min(7, Math.floor(terminalRows / 4));
            const borderRows = width >= 8 ? 2 : 0;
            const height = Math.max(1, terminalRows - 1 - editorRows - borderRows);
            const inner = Math.max(1, width - 4);
            columns = Math.max(
              1,
              Math.min(3, Math.floor((inner + 2) / 24), matches.length),
            );
            const keys: [string, string][] = [
              [columns > 1 ? "←↑↓→" : "↑↓", "Move"],
              ["/", "Search"],
              ["Del", "Forget"],
              ["I", "Import"],
              ["E", "Export"],
              ["Esc", "Close"],
            ];
            const title = theme.fg("accent", theme.bold("Personal dictionary"));
            const summary =
              theme.fg(
                "muted",
                `${formatCount(rows.length, "word")} · ${total} · `,
              ) +
              theme.fg(
                learning ? "success" : "warning",
                "Learning " + (learning ? "on" : "off"),
              );
            const space = inner - visibleWidth(title) - visibleWidth(summary);
            const lines =
              space > 1
                ? [title + " ".repeat(space) + summary]
                : [title, ...wrapTextWithAnsi(summary, inner)];
            const footerLines = () =>
              hints(theme, inner, keys).slice(-Math.max(1, height - 5));
            const availableRows = (footer: string[], scrolling = false) =>
              Math.max(
                1,
                height -
                  lines.length -
                  footer.length -
                  2 -
                  Number(Boolean(filter)) -
                  Number(Boolean(notice)) -
                  Number(scrolling),
              );
            let footer = footerLines();
            const scrolling = matches.length > columns * availableRows(footer);
            if (scrolling) {
              keys.splice(1, 0, ["PgUp/PgDn", "Page"]);
              footer = footerLines();
            }
            pageSize = columns * availableRows(footer, scrolling);
            const rowCount = Math.ceil(matches.length / columns);
            const cursorRow = Math.floor(cursor / columns);
            let topRow = Math.floor(top / columns);
            topRow = Math.min(
              topRow,
              cursorRow,
              Math.max(0, rowCount - pageSize / columns),
            );
            topRow = Math.max(0, topRow, cursorRow - pageSize / columns + 1);
            top = topRow * columns;

            const page = matches.slice(top, top + pageSize);
            if (filter)
              lines.push(
                theme.fg("accent", "Search ") + theme.fg("text", filter),
              );
            if (scrolling)
              lines.push(
                theme.fg(
                  "dim",
                  `${top + 1}–${top + page.length} of ${matches.length}`,
                ),
              );
            if (page.length)
              lines.push(
                ...gridLines(inner, theme, page, cursor - top, columns),
              );
            else
              lines.push(
                theme.fg(
                  "muted",
                  filter ? "No matching words" : "No learned words yet",
                ),
              );
            if (notice) lines.push(theme.fg(noticeType, notice));
            const contentHeight = height - footer.length;
            return frame(viewport, width, theme, [
              ...lines.slice(0, contentHeight),
              ...Array<string>(Math.max(0, contentHeight - lines.length)).fill(""),
              ...footer,
            ]);
          },
          invalidate() {},
          handleInput(data) {
            if (matchesKey(data, "escape")) return done({ kind: "close" });
            if (matchesKey(data, "/")) return done({ kind: "search" });
            if (matchesKey(data, "i") || matchesKey(data, "shift+i"))
              return done({ kind: "import" });
            if (matchesKey(data, "e") || matchesKey(data, "shift+e"))
              return done({ kind: "export" });
            if (matchesKey(data, "delete") && matches[cursor])
              return done({ kind: "forget", word: matches[cursor].word });
            const col = cursor % columns;
            const step =
              matchesKey(data, "left") && col > 0
                ? -1
                : matchesKey(data, "right") && col + 1 < columns
                  ? 1
                  : matchesKey(data, "up") && cursor >= columns
                    ? -columns
                    : matchesKey(data, "down") &&
                        cursor - col + columns < matches.length
                      ? columns
                      : matchesKey(data, "pageUp")
                        ? -pageSize
                        : matchesKey(data, "pageDown")
                          ? pageSize
                          : 0;
            if (step && matches.length) {
              cursor = Math.max(0, Math.min(cursor + step, matches.length - 1));
              tui.requestRender();
            }
          },
        };
      },
      {
        overlay: true,
        overlayOptions: {
          width: "100%",
          anchor: "top-center",
          margin: { top: 1 },
        },
      },
    );

    if (action.kind === "close") return;
    notice = "";
    noticeType = "success";
    try {
      if (action.kind === "search") {
        const value = await ui.input(
          "Find a word",
          "Enter part of a word, or leave blank to clear",
        );
        if (value !== undefined) {
          filter = stripTerminalSequences(value.trim()).replace(/\p{Cc}/gu, "");
          top = cursor = 0;
        }
      } else if (action.kind === "forget") {
        if (await confirmForget(ctx, action.word)) {
          const removed = await store.forgetWord(action.word);
          onEdit();
          if (!removed) noticeType = "warning";
          notice = removed ? `Forgot ${action.word}` : "Word already removed";
          state = await store.readPersonalDictionary();
          rows = rankWords(state, Date.now());
        }
      } else {
        const importing = action.kind === "import";
        const input = await ui.input(
          importing
            ? "Import personal dictionary"
            : "Export personal dictionary",
          "Path to a JSON file",
        );
        if (!input?.trim()) continue;
        const path = resolve(ctx.cwd, input.trim());
        if (importing) {
          const added = await store.importDictionary(path);
          onEdit();
          notice = `Imported ${formatCount(added.words, "word")} and ${formatCount(added.pairs, "prefix entry", "prefix entries")}`;
          const selected = matches[cursor]?.word;
          state = await store.readPersonalDictionary();
          rows = rankWords(state, Date.now());
          const index = rows
            .filter(({ word }) => !query || searchKey(word).includes(query))
            .findIndex(({ word }) => word === selected);
          if (index >= 0) cursor = index;
        } else {
          const count = await store.exportDictionary(path);
          notice = `Exported ${formatCount(count, "word")}`;
        }
      }
    } catch (error) {
      noticeType = "error";
      notice = stripTerminalSequences(
        error instanceof Error ? error.message : String(error),
      ).replace(/\p{Cc}/gu, " ");
    }
  }
}
