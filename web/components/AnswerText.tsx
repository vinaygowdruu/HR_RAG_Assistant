"use client";

import { Fragment } from "react";

/** Renders an answer: paragraphs, simple lists, **bold**, and [n] citation chips. */
export default function AnswerText({
  text,
  onCite,
  available,
}: {
  text: string;
  onCite?: (n: number) => void;
  available?: Set<number>;
}) {
  const blocks = text.split(/\n{2,}/);
  return (
    <div className="answer-text">
      {blocks.map((block, i) => {
        const lines = block.split("\n").filter((l) => l.trim());
        const isList = lines.length > 0 && lines.every((l) => /^\s*([-*•]|\d+[.)])\s+/.test(l));
        if (isList) {
          const ordered = /^\s*\d/.test(lines[0]);
          const items = lines.map((l, j) => (
            <li key={j}>{inline(l.replace(/^\s*([-*•]|\d+[.)])\s+/, ""), onCite, available)}</li>
          ));
          return ordered ? <ol key={i}>{items}</ol> : <ul key={i}>{items}</ul>;
        }
        if (block.trim().startsWith("|")) {
          return (
            <pre key={i} className="table-block">
              {block}
            </pre>
          );
        }
        return (
          <p key={i}>
            {lines.map((l, j) => (
              <Fragment key={j}>
                {j > 0 && <br />}
                {inline(l, onCite, available)}
              </Fragment>
            ))}
          </p>
        );
      })}
    </div>
  );
}

function inline(line: string, onCite?: (n: number) => void, available?: Set<number>) {
  const parts = line.split(/(\[\d+\]|\*\*[^*]+\*\*)/g);
  return parts.map((part, k) => {
    const cite = part.match(/^\[(\d+)\]$/);
    if (cite) {
      const n = Number(cite[1]);
      if (available && !available.has(n)) return null;
      return (
        <button key={k} className="cite-chip" onClick={() => onCite?.(n)} title={`Open source ${n}`}>
          {n}
        </button>
      );
    }
    const bold = part.match(/^\*\*([^*]+)\*\*$/);
    if (bold) return <strong key={k}>{bold[1]}</strong>;
    return <Fragment key={k}>{part}</Fragment>;
  });
}
