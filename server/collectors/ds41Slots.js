import fs from "node:fs";
import path from "node:path";
import { HOST_PATHS } from "../config.js";

/**
 * `--max-slots` of the ds41-serve process bound to `port` on this host, or null.
 * @param {number} port
 * @param {string} [procDir]
 * @returns {number | null}
 */
export function readDs41ServeSlots(port, procDir = HOST_PATHS.PROC) {
  let pids;
  try {
    pids = fs.readdirSync(procDir).filter((name) => /^\d+$/.test(name));
  } catch {
    return null;
  }
  for (const pid of pids) {
    let argv;
    try {
      argv = fs.readFileSync(path.join(procDir, pid, "cmdline"), "utf8").split("\0");
    } catch {
      continue;
    }
    if (!argv.some((arg) => path.basename(arg) === "ds41-serve")) continue;
    const valueOf = (flag) => (argv.includes(flag) ? argv[argv.indexOf(flag) + 1] : undefined);
    if (!valueOf("--bind")?.endsWith(`:${port}`)) continue;
    const slots = Number(valueOf("--max-slots"));
    if (Number.isInteger(slots) && slots > 0) return slots;
  }
  return null;
}
