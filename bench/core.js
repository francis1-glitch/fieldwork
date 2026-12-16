/* Bench core: suite parsing, prompts, answer extraction and grading.
   Pure functions, no DOM, so the same file runs in the page and in a Node test.
   Grading mirrors evals/grade.py in the skills repo: numbers within the key's
   tolerance, choices by normalized exact match. */
(function (root) {
  "use strict";

  var SRC = "https://raw.githubusercontent.com/Gitstola/accounting-claude-skills/main/";

  var SUITES = [
    { id: "s-corp-basis", label: "S corp basis" },
    { id: "partnership-basis", label: "Partnership basis" },
    { id: "form-1040-review", label: "1040 review" },
    { id: "state-nexus", label: "State nexus" }
  ];

  function urls(suiteId) {
    return {
      cases: SRC + "evals/" + suiteId + "/cases.md",
      key: SRC + "evals/" + suiteId + "/answer_key.json",
      playbook: SRC + "skills/" + suiteId + "/SKILL.md"
    };
  }

  // cases.md layout (written by evals/common.py write_suite):
  //   # Test cases: <skill>
  //   <intro paragraph(s)>
  //   ## How to answer ...
  //   ## Case N: Title ... (facts, "Questions:", "- **id** prompt")
  function parseCases(md) {
    var text = String(md).replace(/\r\n/g, "\n");
    var lines = text.split("\n");
    var intro = [];
    var i = 0;
    if (lines[0] && lines[0].indexOf("# ") === 0) i = 1;
    for (; i < lines.length; i++) {
      if (/^## /.test(lines[i])) break;
      intro.push(lines[i]);
    }
    var cases = [];
    var re = /^## Case (\d+): (.*)$/;
    var cur = null;
    for (; i < lines.length; i++) {
      var m = re.exec(lines[i]);
      if (m) {
        if (cur) cases.push(finish(cur));
        cur = { n: Number(m[1]), title: m[2].trim(), lines: [lines[i]] };
      } else if (cur) {
        if (/^## /.test(lines[i])) { cases.push(finish(cur)); cur = null; }
        else cur.lines.push(lines[i]);
      }
    }
    if (cur) cases.push(finish(cur));
    return { intro: intro.join("\n").trim(), cases: cases };

    function finish(c) {
      return { n: c.n, title: c.title, block: c.lines.join("\n").trim() };
    }
  }

  // Some cases say "Same facts as Case 5, except...". Each case is sent on its
  // own, so prepend the facts (not the questions) of every case it points to.
  function referencedCases(cases, c) {
    var body = c.block.split("\n").slice(1).join("\n");
    var seen = {}, out = [];
    var re = /\bCase (\d+)\b/g, m;
    while ((m = re.exec(body))) {
      var n = Number(m[1]);
      if (n === c.n || seen[n]) continue;
      seen[n] = true;
      for (var i = 0; i < cases.length; i++) if (cases[i].n === n) out.push(cases[i]);
    }
    return out;
  }

  function factsOnly(block) {
    var cut = block.search(/^Questions:/m);
    return (cut >= 0 ? block.slice(0, cut) : block).trim();
  }

  function withReferences(cases, c) {
    var refs = referencedCases(cases, c);
    if (!refs.length) return c.block;
    var pre = refs.map(function (r) {
      return "For reference, the facts of " + factsOnly(r.block).replace(/^## /, "") + "\n";
    }).join("\n");
    return pre + "\n" + c.block;
  }

  var RULES = [
    "Answer format: reply with ONLY one JSON object, no other text, mapping each question ID in this case to its answer.",
    "- Number questions: a plain number, no commas or currency signs. Percentages as a number, for example 23.75 for 23.75%.",
    "- Choice questions: exactly one of the listed choices, spelled as shown.",
    "Answer every ID."
  ].join("\n");

  var SYSTEM = "You are taking a CPA-level accounting test. Work carefully, then answer exactly in the requested format.";

  function buildMessages(intro, caseBlock, playbook) {
    var system = SYSTEM;
    if (playbook) {
      system += "\n\nFollow this playbook for the task:\n\n" + String(playbook).trim();
    }
    var user = (intro ? intro + "\n\n" : "") + RULES + "\n\n" + caseBlock;
    return [
      { role: "system", content: system },
      { role: "user", content: user }
    ];
  }

  // Pull the text out of whatever shape the chat API returns.
  function textOf(r) {
    if (r == null) return "";
    if (typeof r === "string") return r;
    var m = r.message || r;
    var c = m && m.content;
    if (typeof c === "string") return c;
    if (Array.isArray(c)) {
      return c.map(function (p) {
        return typeof p === "string" ? p : (p && (p.text || "")) || "";
      }).join("");
    }
    if (typeof r.text === "string") return r.text;
    try { var s = String(r); return s === "[object Object]" ? "" : s; } catch (e) { return ""; }
  }

  // Find the answers object in a model reply. Tolerates reasoning tags,
  // code fences and prose around the JSON.
  function extractAnswers(text) {
    var t = String(text || "");
    t = t.replace(/<think>[\s\S]*?<\/think>/gi, "");
    var tries = [];
    var fence = /```(?:json)?\s*([\s\S]*?)```/gi, fm;
    while ((fm = fence.exec(t))) tries.push(fm[1]);
    tries.push(t);
    for (var k = 0; k < tries.length; k++) {
      var obj = lastObject(tries[k]);
      if (obj) return obj;
    }
    return null;
  }

  // Scan for balanced {...} spans and return the last one that parses to a plain object.
  function lastObject(s) {
    var found = null;
    for (var start = 0; start < s.length; start++) {
      if (s[start] !== "{") continue;
      var depth = 0, inStr = false, esc = false;
      for (var j = start; j < s.length; j++) {
        var ch = s[j];
        if (inStr) {
          if (esc) esc = false;
          else if (ch === "\\") esc = true;
          else if (ch === '"') inStr = false;
          continue;
        }
        if (ch === '"') inStr = true;
        else if (ch === "{") depth++;
        else if (ch === "}") {
          depth--;
          if (depth === 0) {
            try {
              var v = JSON.parse(s.slice(start, j + 1));
              if (v && typeof v === "object" && !Array.isArray(v)) { found = v; start = j; }
            } catch (e) { /* not JSON, keep scanning */ }
            break;
          }
        }
      }
    }
    return found;
  }

  function norm(s) {
    return String(s).trim().toLowerCase().replace(/_/g, " ").split(/\s+/).join(" ");
  }

  function toNum(v) {
    if (typeof v === "number") return v;
    var s = String(v).replace(/,/g, "").replace(/\$/g, "").replace(/%/g, "").trim();
    if (s.charAt(0) === "(" && s.charAt(s.length - 1) === ")") s = "-" + s.slice(1, -1);
    if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(s)) return NaN;
    return Number(s);
  }

  // checks: answer_key "checks" for one case. answers: object or null.
  function gradeCase(checks, answers) {
    var a = answers || {};
    return checks.map(function (c) {
      var got = Object.prototype.hasOwnProperty.call(a, c.id) ? a[c.id] : undefined;
      var ok = false;
      if (got !== undefined && got !== null) {
        if (c.type === "number") {
          var n = toNum(got);
          ok = isFinite(n) && Math.abs(n - c.expected) <= c.tolerance;
        } else {
          ok = norm(got) === norm(c.expected);
        }
      }
      return { id: c.id, ok: ok, expected: c.expected, got: got === undefined ? null : got, check: c.check };
    });
  }

  function checksByCase(key) {
    var out = {};
    (key.checks || []).forEach(function (c) {
      (out[c.case] = out[c.case] || []).push(c);
    });
    return out;
  }

  // Fixed sample: perSuite case numbers spread evenly through the suite.
  // Same cases every time, for every model, so a sampled run of an expensive
  // model lines up case by case with a full run of a cheap one.
  function sampleCases(cases, perSuite) {
    var n = cases.length;
    if (!perSuite || perSuite >= n) return cases.map(function (c) { return c.n; });
    var out = [];
    for (var i = 0; i < perSuite; i++) {
      var idx = Math.min(n - 1, Math.floor((i + 0.5) * n / perSuite));
      if (out.indexOf(cases[idx].n) < 0) out.push(cases[idx].n);
    }
    return out;
  }

  // ---------- OpenRouter ----------
  var OR_URL = "https://openrouter.ai/api/v1/chat/completions";
  var OR_MAX_TOKENS = 32000;

  // Request body. A pinned host goes in provider.order with fallbacks off, so
  // every call in a run hits the same host or fails loudly instead of drifting.
  function openRouterBody(model, messages, host) {
    var body = { model: model, messages: messages, max_tokens: OR_MAX_TOKENS, usage: { include: true } };
    if (host) body.provider = { order: [host], allow_fallbacks: false };
    return body;
  }

  // Answer text, finish reason, host that served it, and what it cost.
  function openRouterReply(resp) {
    var ch = (resp && resp.choices && resp.choices[0]) || {};
    var u = (resp && resp.usage) || {};
    var det = u.completion_tokens_details || u.output_tokens_details || {};
    var cost = typeof u.cost === "number" ? u.cost : (u.cost != null && isFinite(Number(u.cost)) ? Number(u.cost) : null);
    return {
      text: textOf(ch),
      finish: ch.finish_reason || ch.native_finish_reason || null,
      host: (resp && resp.provider) || null,
      cost: cost,
      tokens: {
        input: u.prompt_tokens != null ? u.prompt_tokens : (u.input_tokens != null ? u.input_tokens : null),
        output: u.completion_tokens != null ? u.completion_tokens : (u.output_tokens != null ? u.output_tokens : null),
        reasoning: det.reasoning_tokens != null ? det.reasoning_tokens : null
      }
    };
  }

  // Spend for a set of saved case records: total, per case, per correct check.
  function spend(records) {
    // Only records with a price count toward the ratios, so a mix of priced
    // and unpriced calls can't understate cost per correct check.
    var total = 0, priced = 0, cases = 0, passed = 0;
    records.forEach(function (rec) {
      cases++;
      if (typeof rec.cost !== "number") return;
      total += rec.cost; priced++;
      (rec.rows || []).forEach(function (r) { if (r.ok) passed++; });
    });
    return {
      total: total, priced: priced, cases: cases, passed: passed,
      perCase: priced ? total / priced : null,
      perCorrect: priced && passed ? total / passed : null
    };
  }

  var api = {
    SRC: SRC, SUITES: SUITES, urls: urls, parseCases: parseCases, RULES: RULES, SYSTEM: SYSTEM,
    referencedCases: referencedCases, withReferences: withReferences,
    buildMessages: buildMessages, textOf: textOf, extractAnswers: extractAnswers,
    norm: norm, toNum: toNum, gradeCase: gradeCase, checksByCase: checksByCase,
    sampleCases: sampleCases, OR_URL: OR_URL, OR_MAX_TOKENS: OR_MAX_TOKENS,
    openRouterBody: openRouterBody, openRouterReply: openRouterReply, spend: spend
  };
  root.BenchCore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
