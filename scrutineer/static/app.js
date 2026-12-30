const EXAMPLES = [
  "How fast can a car go in the pit lane?",
  "How much electrical power can the ERS-K deliver?",
  "What happens if a driver uses only one dry tyre specification in the Race?",
  "How many gearbox ratios must a car have?",
  "Who won the 2025 championship?",
];

const $ = (id) => document.getElementById(id);

/** Create an element. Text always goes in as text, never as HTML. */
function element(tag, { className, text, ...attributes } = {}, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

/* ---------- Answers (left) ---------- */

/** Show an answer, turning each [2] or [1, 3] into buttons that open the source. */
function renderAnswer(target, text, sources) {
  target.replaceChildren();
  for (const part of text.split(/(\[\d+(?:\s*,\s*\d+)*\])/)) {
    if (!/^\[\d/.test(part)) {
      target.append(part);
      continue;
    }
    for (const number of part.match(/\d+/g)) {
      const source = sources[number - 1];
      if (!source) continue;
      const button = element("button", {
        className: "cite",
        type: "button",
        text: source.label.replace(/^Article /, ""),
        title: `Show ${source.label}`,
      });
      button.addEventListener("click", () => showSources(sources, source.n));
      target.append(button);
    }
  }
}

function seconds(ms) {
  return `${(ms / 1000).toFixed(1)} s`;
}

/** One line under the answer that says how far to trust it. */
function verdict(done) {
  if (done.refused_by === "search") {
    return ["stop", "No rule matched well enough, so the language model was not asked."];
  }
  if (done.refused_by === "model") {
    return ["stop", "The closest rules do not answer this. They are listed so you can check."];
  }
  const { cited, invalid_citations: invalid, unsupported_numbers: numbers } = done.check;
  if (numbers.length) {
    return ["warn", `Check this yourself: ${numbers.join(", ")} is not in the cited rule.`];
  }
  if (invalid.length) return ["warn", "Check this yourself: a citation points to no source."];
  if (!cited.length) return ["warn", "Check this yourself: the answer cites no rule."];
  return ["ok", "Checked: the citations exist and every number is in the cited rule."];
}

async function ask(question) {
  $("welcome")?.remove();
  const answer = element("p", { className: "answer waiting", text: "Searching the regulations…" });
  const footer = element("p", { className: "footer" });
  const entry = element("article", {}, element("h3", { text: question }), answer, footer);
  $("log").append(entry);
  entry.scrollIntoView({ block: "start", behavior: "smooth" });

  let sources = [];
  let searchMs = 0;
  let text = "";
  const handle = {
    sources(event) {
      sources = event.sources;
      searchMs = event.search_ms;
      if (sources.length) showSources(sources, 1);
      answer.textContent = "Reading the rules…";
    },
    token(event) {
      text += event.text;
      answer.classList.remove("waiting");
      renderAnswer(answer, text, sources);
    },
    done(event) {
      const [kind, message] = verdict(event);
      const timing = `Found in ${seconds(searchMs)}, answered in ${seconds(event.total_ms)}.`;
      footer.append(element("span", { className: kind, text: message }), ` ${timing}`);
      if (event.check?.cited.length) showSources(sources, event.check.cited[0]);
    },
    error(event) {
      fail(event.message);
    },
  };
  function fail(message) {
    answer.className = "answer failed";
    answer.textContent = message;
  }

  setBusy(true);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (response.status === 422) return fail("Ask a question of 3 to 500 characters.");
    if (!response.ok) return fail("The server had a problem. Its terminal window shows why.");
    for await (const event of readEvents(response.body)) handle[event.type](event);
  } catch {
    fail("The connection to the server was lost. Is it still running?");
  } finally {
    setBusy(false);
  }
}

/** Read server-sent events from a fetch response. */
async function* readEvents(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) yield JSON.parse(event.slice("data: ".length));
  }
}

function setBusy(busy) {
  $("form").querySelector("button").disabled = busy;
  if (!busy) $("question").focus();
}

/* ---------- Rules (right) ---------- */

function showSources(sources, selected) {
  $("evidence").hidden = false;
  $("sources").replaceChildren(
    ...sources.map((source) => {
      const name = element("button", { type: "button", text: source.label });
      name.addEventListener("click", () => showSources(sources, source.n));
      const row = element(
        "tr",
        {},
        element("td", {}, name),
        element("td", { text: source.bm25_rank ?? "–" }),
        element("td", { text: source.dense_rank ?? "–" }),
        element("td", { text: source.fused_rank ?? "–" }),
        element("td", { text: source.score.toFixed(2) }),
      );
      if (source.n === selected) row.setAttribute("aria-selected", "true");
      return row;
    }),
  );
  showRule(sources[selected - 1]);
}

function showRule(source) {
  const link = element("a", {
    href: `${source.pdf_url}#page=${source.pages[0].page}`,
    target: "_blank",
    rel: "noreferrer",
    text: "Open the PDF on fia.com",
  });
  const pages = source.pages.map(({ page, top }) => {
    const image = element("img", {
      src: `/api/chunks/${source.chunk_id}/pages/${page}.png`,
      alt: `Page ${page} of Section ${source.section} with ${source.label} marked`,
    });
    const frame = element("div", { className: "sheet", tabindex: "0" }, image);
    // Scroll the page so that the marked rule is in view
    image.addEventListener("load", () => {
      frame.scrollTop = Math.max(0, top * image.clientHeight - 40);
    });
    const caption = element("figcaption", { text: `Section ${source.section}, page ${page}` });
    return element("figure", {}, caption, frame);
  });
  const text = element(
    "details",
    {},
    element("summary", { text: "Text given to the language model" }),
    element("p", { className: "passage", text: `${source.header}\n\n${source.text}` }),
  );
  $("rule").replaceChildren(element("p", { className: "path", text: source.header }), ...pages);
  $("rule").append(text, link);
}

/* ---------- Start ---------- */

async function showStatus() {
  try {
    const { rules, llm } = await (await fetch("/api/health")).json();
    const count = `${rules.toLocaleString("en")} rules indexed.`;
    if (!llm.reachable) $("status").textContent = `${count} The language model is not running.`;
    else if (!llm.installed) $("status").textContent = `${count} Model ${llm.model} is missing.`;
    else $("status").textContent = `${count} Answers by ${llm.model}.`;
  } catch {
    $("status").textContent = "The server does not respond.";
  }
}

for (const example of EXAMPLES) {
  const button = element("button", { type: "button", text: example });
  button.addEventListener("click", () => ask(example));
  $("examples").append(element("li", {}, button));
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  $("question").value = "";
  ask(question);
});

showStatus();
$("question").focus();
