// The whole page: send a file, poll until the job is done, show the report.
"use strict";

const byId = (id) => document.getElementById(id);
const statusLine = byId("status");
const bar = byId("progress");
const buttons = [byId("go"), byId("sample")];

function busy(isBusy) {
  for (const button of buttons) button.disabled = isBusy;
  bar.hidden = !isBusy;
}

function fail(message) {
  statusLine.textContent = message;
  busy(false);
}

async function readError(response) {
  try {
    return (await response.json()).detail || response.statusText;
  } catch {
    return response.statusText;
  }
}

async function follow(job) {
  while (job.status === "queued" || job.status === "running") {
    bar.value = job.fraction;
    statusLine.textContent = job.status === "queued"
      ? "Waiting for another file to finish"
      : `${job.stage}, ${job.rows.toLocaleString()} rows`;
    await new Promise((resolve) => setTimeout(resolve, 500));
    const response = await fetch(`jobs/${job.id}`);
    if (!response.ok) return fail(await readError(response));
    job = await response.json();
  }
  if (job.status === "failed") return fail(job.error || "The file could not be analysed.");
  statusLine.textContent = `Done: ${job.rows.toLocaleString()} rows`;
  byId("report").src = `jobs/${job.id}/report`;
  byId("open").href = `jobs/${job.id}/report`;
  byId("download").href = `jobs/${job.id}/csv`;
  byId("result").hidden = false;
  busy(false);
}

async function start(request) {
  byId("result").hidden = true;
  bar.value = 0;
  busy(true);
  statusLine.textContent = "Uploading";
  try {
    const response = await request();
    if (!response.ok) return fail(await readError(response));
    await follow(await response.json());
  } catch {
    fail("Could not reach the server.");
  }
}

byId("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = byId("file").files[0];
  if (!file) return fail("Choose a file first.");
  const query = new URLSearchParams({ filename: file.name });
  const textColumn = byId("text-column").value.trim();
  const dateColumn = byId("date-column").value.trim();
  if (textColumn) query.set("text_column", textColumn);
  if (dateColumn) query.set("date_column", dateColumn);
  start(() => fetch(`jobs?${query}`, { method: "POST", body: file }));
});

byId("sample").addEventListener("click", () => {
  start(() => fetch("jobs/sample", { method: "POST" }));
});
