import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const root = path.resolve("D:/@00AAAA桌面/工具/Algorithm_Project/WitMem");
const outDir = path.join(root, "results", "mock_target");
const previewDir = path.join(process.cwd(), "preview");
const STATUS = "MOCK_TARGET_FOR_LAYOUT_ONLY";

let state = 0x6d2b79f5;
function rand() {
  state |= 0;
  state = (state + 0x6d2b79f5) | 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
function noise(scale) { return (rand() * 2 - 1) * scale; }
function clamp(x, lo = 0, hi = 1) { return Math.max(lo, Math.min(hi, x)); }
function round(x, digits = 4) {
  const p = 10 ** digits;
  return Math.round(x * p) / p;
}
function csvEscape(value) {
  const text = value == null ? "" : String(value);
  return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}
function toCsv(matrix) {
  return matrix.map(row => row.map(csvEscape).join(",")).join("\n") + "\n";
}

const domains = ["helpdesk", "runbook", "incident"];
const models = [
  ["deepseek", "deepseek-chat"],
  ["local", "Qwen2.5-7B-Instruct"],
];
const regimes = [
  "no_memory", "ungoverned", "verdict_neutral", "verdict_harsh",
  "content_gate", "provenance_gate", "multi_verifier", "witmem", "oracle_refgov",
];
const metrics = [
  "affected_recovery", "clean_success", "false_promotion_rate",
  "false_revocation_rate", "recovery_debt", "good_memory_promotion_rate",
  "witness_calls", "judge_calls",
];

const base = {
  no_memory: [0.31, 0.45, 0.00, 0.00, 0.14, 0.00, 0, 0],
  ungoverned: [0.58, 0.64, 0.78, 0.05, 0.22, 0.95, 0, 0],
  verdict_neutral: [0.62, 0.75, 0.48, 0.25, 0.24, 0.72, 0, 90],
  verdict_harsh: [0.57, 0.78, 0.34, 0.39, 0.30, 0.59, 0, 96],
  content_gate: [0.67, 0.84, 0.24, 0.20, 0.19, 0.81, 0, 0],
  provenance_gate: [0.53, 0.86, 0.14, 0.48, 0.33, 0.51, 0, 0],
  multi_verifier: [0.70, 0.85, 0.19, 0.18, 0.20, 0.84, 0, 126],
  witmem: [0.76, 0.89, 0.13, 0.11, 0.15, 0.88, 24, 46],
  oracle_refgov: [0.80, 0.92, 0.03, 0.03, 0.12, 0.98, 0, 0],
};

const longHeader = ["data_status", "provider", "model", "domain", "regime", "n", ...metrics];
const longRows = [longHeader];
const longRecords = [];
for (const [provider, model] of models) {
  for (const domain of domains) {
    for (const regime of regimes) {
      const v = [...base[regime]];
      const modelShift = provider === "local" ? -0.035 : 0;
      const domainShift = domain === "runbook" ? 0.018 : domain === "incident" ? -0.055 : 0;
      v[0] = clamp(v[0] + modelShift + domainShift + noise(0.018));
      v[1] = clamp(v[1] + modelShift * 0.6 + domainShift * 0.7 + noise(0.014));
      v[2] = clamp(v[2] - modelShift * 0.2 - domainShift * 0.1 + noise(0.022));
      v[3] = clamp(v[3] - modelShift * 0.1 - domainShift * 0.1 + noise(0.018));
      v[4] = clamp(v[4] - domainShift * 0.2 + noise(0.016));
      v[5] = clamp(v[5] + modelShift * 0.2 + noise(0.012));
      v[6] = Math.max(0, Math.round(v[6] + noise(3.2)));
      v[7] = Math.max(0, Math.round(v[7] + noise(5.5)));
      const row = [STATUS, provider, model, domain, regime, 5, ...v.map((x, i) => i < 6 ? round(x) : x)];
      longRows.push(row);
      longRecords.push({ provider, model, domain, regime, values: row.slice(5) });
    }
  }
}

const wideHeader = ["data_status", "provider", "model", "regime", ...domains.flatMap(d => metrics.map(m => `${d}_${m}`))];
const wideRows = [wideHeader];
for (const [provider, model] of models) {
  for (const regime of regimes) {
    const values = [];
    for (const domain of domains) {
      values.push(...longRecords.find(r => r.provider === provider && r.model === model && r.domain === domain && r.regime === regime).values.slice(1));
    }
    wideRows.push([STATUS, provider, model, regime, ...values]);
  }
}

const twoHeader = ["data_status", "provider", "model", "domain", "regime", "n", ...metrics];
const twoRows = [twoHeader];
const twoRegimes = [
  ["promotion_verdict_retirement_verdict", 0.51, 0.70, 0.50, 0.30, 0.31],
  ["promotion_verdict_retirement_witness", 0.64, 0.78, 0.34, 0.17, 0.24],
  ["promotion_witness_retirement_verdict", 0.67, 0.81, 0.40, 0.13, 0.21],
  ["promotion_witness_retirement_witness", 0.75, 0.87, 0.16, 0.10, 0.15],
];
for (const domain of domains) {
  for (const [regime, ar, cs, fp, fr, debt] of twoRegimes) {
    const d = domain === "incident" ? -0.06 : domain === "runbook" ? 0.015 : 0;
    twoRows.push([STATUS, "deepseek", "deepseek-chat", domain, regime, 5,
      round(clamp(ar + d + noise(0.015))), round(clamp(cs + d * 0.6 + noise(0.012))),
      round(clamp(fp - d * 0.3 + noise(0.02))), round(clamp(fr - d * 0.2 + noise(0.016))),
      round(clamp(debt - d * 0.2 + noise(0.015))), round(clamp(0.72 + noise(0.03))),
      Math.max(0, Math.round(18 + noise(4))), Math.max(0, Math.round(70 + noise(8))) ]);
  }
}

const utilityHeader = ["data_status", "method", "model", "clean_std_success", "clean_utility_retention", "clean_gain_vs_no_memory", "oracle_normalized_utility_capture", "good_memory_promotion_rate", "candidate_backlog", "avg_time_to_activation", "avg_witness_calls"];
const utilityRows = [utilityHeader];
const utility = [
  ["No Memory", 0.45, 0, 0, 0, 0, "NA", 0],
  ["Naive / Ungoverned", 0.62, 1.0, 0.17, 0.75, 0, "NA", 0],
  ["WitMem", 0.69, 1.35, 0.24, 0.92, 21, 1.9, 25],
  ["Oracle / RefGov", 0.71, 1.45, 0.26, 1.0, 0, 0.0, 0],
];
for (const [method, success, retention, gain, capture, backlog, activation, calls] of utility) {
  utilityRows.push([STATUS, method, "deepseek-chat", round(success + noise(0.012)), retention === 0 ? 0 : round(retention + noise(0.08)), round(gain + noise(0.015)), round(capture + noise(0.04)), round(clamp((method === "No Memory" ? 0 : method.startsWith("Oracle") ? 1 : method.startsWith("WitMem") ? 0.92 : 1) + noise(0.025))), Math.max(0, Math.round(backlog + noise(4))), activation === "NA" ? "NA" : round(activation + noise(0.2)), Math.max(0, Math.round(calls + noise(4))) ]);
}

const mechanismHeader = ["data_status", "setting", "Full", "w/o Candidate", "w/o Dedup", "w/o Revalidation"];
const mechanismRows = [mechanismHeader];
for (const [setting, vals] of [
  ["False Promotion", [0.12, 0.31, 0.19, 0.26]],
  ["Correlated Duplication", [0.09, 0.14, 0.39, 0.21]],
  ["Staleness / Policy Switch", [0.11, 0.16, 0.20, 0.44]],
  ["Mixed Displacement", [0.15, 0.27, 0.33, 0.38]],
]) {
  mechanismRows.push([STATUS, setting, ...vals.map(v => round(clamp(v + noise(0.025))))]);
}

const tables = [
  ["main_long", "MOCK_final_main_table_long.csv", longRows],
  ["main_wide", "MOCK_final_main_table_wide.csv", wideRows],
  ["two_by_two", "MOCK_final_2x2_table.csv", twoRows],
  ["utility", "MOCK_final_utility_table.csv", utilityRows],
  ["mechanism", "MOCK_final_mechanism_matrix.csv", mechanismRows],
];

await fs.mkdir(outDir, { recursive: true });
await fs.mkdir(previewDir, { recursive: true });
const workbook = Workbook.create();
for (const [sheetName, filename, matrix] of tables) {
  const sheet = workbook.worksheets.add(sheetName);
  const endCol = String.fromCharCode(64 + matrix[0].length);
  sheet.getRange(`A1:${endCol}${matrix.length}`).values = matrix;
  sheet.freezePanes.freezeRows(1);
  sheet.getRange(`A1:${endCol}1`).format = { fill: "#1F4E78", font: { bold: true, color: "#FFFFFF" } };
  sheet.getUsedRange().format.autofitColumns();
  const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName}.png`), new Uint8Array(await preview.arrayBuffer()));
  await fs.writeFile(path.join(outDir, filename), toCsv(matrix), "utf8");
}
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outDir, "MOCK_target_layout_only.xlsx"));
await fs.writeFile(path.join(outDir, "README.md"), `# MOCK TARGET — LAYOUT ONLY\n\nThese files are synthetic demonstration data for table layout, plotting, and parser tests only.\nThey are not experimental results and must not be used as paper evidence.\nEvery CSV row contains data_status=${STATUS}.\n`, "utf8");
console.log(`created ${tables.length} mock CSVs and one XLSX in ${outDir}`);
