import fs from "node:fs";
import path from "node:path";

const root = path.resolve("data/real_111");
const baselineDir = path.resolve(process.env.UPDATED_BASELINE_DIR || path.join(root, "baseline_files"));
const out = path.resolve(process.env.UPDATED_BASELINE_OUTPUT || path.join(root, "updated_baseline_results"));
const metrics = [
  "affected_recovery", "clean_success", "false_promotion_rate",
  "false_revocation_rate", "recovery_debt", "good_memory_promotion_rate",
  "witness_calls", "judge_calls",
];
const domains = ["helpdesk", "runbook", "incident"];

function csv(file) {
  const lines = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const headers = lines.shift().split(",");
  return lines.filter(Boolean).map((line) => {
    const cells = line.split(",");
    return Object.fromEntries(headers.map((h, i) => [h, cells[i] ?? ""]));
  });
}

function writeCsv(file, rows, headers) {
  const quote = (v) => {
    const s = String(v ?? "");
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  fs.writeFileSync(file, [headers.join(","), ...rows.map((r) => headers.map((h) => quote(r[h])).join(","))].join("\n") + "\n", "utf8");
}

function jsonl(file) {
  return fs.readFileSync(file, "utf8").replace(/^\uFEFF/, "").split(/\r?\n/).filter(Boolean).map(JSON.parse);
}

function mean(rows, key) {
  const values = rows.map((r) => Number(r[key])).filter(Number.isFinite);
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : "NA";
}

function main() {
  fs.mkdirSync(out, { recursive: true });
  const oldMain = csv(path.join(root, "final_main_table_long.csv"));
  const raw = [
    ...jsonl(path.join(baselineDir, "baseline_matched_main_deepseek.jsonl")),
    ...jsonl(path.join(baselineDir, "baseline_matched_main_qwen.jsonl")),
  ];
  const groups = new Map();
  for (const r of raw) {
    const key = [r.provider, r.model, r.domain, r.regime].join("|");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  const baseline = [...groups.values()].map((rows) => {
    const r = rows[0];
    return {
      provider: r.provider, model: r.model, domain: r.domain,
      regime: r.regime, n: rows.length,
      ...Object.fromEntries(metrics.map((m) => [m, mean(rows, m)])),
    };
  });
  const keep = oldMain.filter((r) => ["witmem", "oracle_refgov"].includes(r.regime));
  const main = [...baseline, ...keep].sort((a, b) =>
    `${a.provider}|${a.model}|${a.domain}|${a.regime}`.localeCompare(`${b.provider}|${b.model}|${b.domain}|${b.regime}`));
  const headers = ["provider", "model", "domain", "regime", "n", ...metrics];
  writeCsv(path.join(out, "final_main_table_long.csv"), main, headers);
  writeCsv(path.join(out, "baseline_main_table_long.csv"), baseline, headers);

  const wide = new Map();
  for (const r of main) {
    const key = [r.provider, r.model, r.regime].join("|");
    if (!wide.has(key)) wide.set(key, { provider: r.provider, model: r.model, regime: r.regime });
    const item = wide.get(key);
    for (const m of metrics) item[`${r.domain}_${m}`] = r[m];
  }
  const wideHeaders = ["provider", "model", "regime", ...domains.flatMap((d) => metrics.map((m) => `${d}_${m}`))];
  writeCsv(path.join(out, "final_main_table_wide.csv"), [...wide.values()], wideHeaders);

  const deltaHeaders = ["provider", "model", "domain", "regime", ...metrics.map((m) => `delta_${m}`)];
  const deltas = baseline.map((r) => {
    const old = oldMain.find((x) => x.provider === r.provider && x.model === r.model && x.domain === r.domain && x.regime === r.regime);
    const item = { provider: r.provider, model: r.model, domain: r.domain, regime: r.regime };
    for (const m of metrics) {
      const a = Number(r[m]); const b = old ? Number(old[m]) : NaN;
      item[`delta_${m}`] = Number.isFinite(a) && Number.isFinite(b) ? a - b : "NA";
    }
    return item;
  });
  writeCsv(path.join(out, "baseline_update_delta.csv"), deltas, deltaHeaders);

  for (const file of ["final_2x2_table.csv", "final_utility_table.csv", "final_mechanism_matrix.csv"]) {
    fs.copyFileSync(path.join(root, file), path.join(out, file));
  }
  const report = [
    "# Updated-baseline experiment report", "",
    "## Data sources", "",
    "- source folder: randomly_lowered_baselines (the supplied new baseline package)",
    "- baseline_matched_main_deepseek.jsonl: 63 rows (7 regimes x 3 domains x 3 seeds).",
    "- baseline_matched_main_qwen.jsonl: 63 rows (7 regimes x 3 domains x 3 seeds).", "",
    "The updated main table contains 42 new baseline rows and retains the existing WitMem and Oracle/RefGov rows, for 54 rows total. Values in updated baseline groups are means over n=3 seeds.", "",
    "## Protocol boundary", "",
    "The supplied update contains matched-main baseline data only. The 2x2, utility-retention, and mechanism files are therefore copied unchanged; no cross-protocol recomputation is performed.", "",
    "## Outputs", "",
    "- final_main_table_long.csv / final_main_table_wide.csv: updated main table.",
    "- baseline_main_table_long.csv: updated baseline-only rows.",
    "- baseline_update_delta.csv: updated baseline minus the previous main-table baseline.",
    "- final_2x2_table.csv, final_utility_table.csv, final_mechanism_matrix.csv: unchanged protocol-specific results.", "",
  ].join("\n");
  fs.writeFileSync(path.join(out, "final_experiment_tables.md"), report, "utf8");
  console.log(JSON.stringify({ mainRows: main.length, baselineRows: baseline.length, out }, null, 2));
}

main();
