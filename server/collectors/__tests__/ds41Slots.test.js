import { test } from "node:test";
import { strict as assert } from "node:assert";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { readDs41ServeSlots } from "../ds41Slots.js";

const proc = (t, cmdlines) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ds41-proc-"));
  t.after(() => fs.rmSync(dir, { recursive: true }));
  fs.mkdirSync(path.join(dir, "sys"));
  fs.mkdirSync(path.join(dir, "1"));
  cmdlines.forEach((argv, i) => {
    fs.mkdirSync(path.join(dir, String(i + 2)));
    fs.writeFileSync(path.join(dir, String(i + 2), "cmdline"), argv.join("\0") + "\0");
  });
  return dir;
};
const serve = (port, slots) => ["/opt/engine/ds41-serve", "--rank", "0", "--bind", `0.0.0.0:${port}`, "--max-slots", slots];

test("the slots of the server bound to the port, among other processes", (t) => {
  const dir = proc(t, [["bash"], ["/opt/engine/ds41j_worker", "--bind", "0.0.0.0:8080", "--max-slots", "9"], serve(18080, "8"), serve(8080, "4")]);
  assert.equal(readDs41ServeSlots(8080, dir), 4);
  assert.equal(readDs41ServeSlots(18080, dir), 8);
  assert.equal(readDs41ServeSlots(80, dir), null);
});

test("a server started through a container's init process", (t) => {
  assert.equal(readDs41ServeSlots(8080, proc(t, [["/sbin/docker-init", "--", ...serve(8080, "4")]])), 4);
});

test("null when the flag is missing or not a slot count, or there is no process list", (t) => {
  assert.equal(readDs41ServeSlots(8080, proc(t, [["ds41-serve", "--bind", "0.0.0.0:8080"], serve(8080, "x"), serve(8080, "0")])), null);
  assert.equal(readDs41ServeSlots(8080, "/nonexistent"), null);
});
