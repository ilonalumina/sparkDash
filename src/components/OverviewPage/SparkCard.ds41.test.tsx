import { expect, it, vi } from "vitest";
import { SparkCard } from "./SparkCard";
import { makeSpark } from "../../testing/fixtures";
import { render } from "../../testing/render";

vi.mock("../../api/client", () => ({
  fetchLaunchers: () => new Promise(() => {}),
  runLauncher: vi.fn(),
  wakeSpark: vi.fn(),
}));

it("shows ds41-serve's decode and requests, and no figure for the prefill it does not publish", () => {
  const spark = makeSpark();
  Object.assign(spark.metrics.llm[0], {
    backend: "ds41", generationTps: 35, prefillTps: 0, requestsRunning: 2, requestsWaiting: 0, slotsActive: 2, slotsTotal: 0,
  });
  const { container } = render(<SparkCard spark={spark} temperatureUnit="celsius" />);
  expect(container.textContent).toMatch(/Decode35\.0tok\/s/);
  expect(container.textContent).toMatch(/Prefill—no live sample/);
  expect(container.textContent).toContain("2 running · 0 queued");
  expect(container.textContent).not.toContain("slots");

  spark.metrics.llm[0].slotsTotal = 24;
  const withTotal = render(<SparkCard spark={{ ...spark }} temperatureUnit="celsius" />).container;
  expect(withTotal.textContent).toContain("2 running · 0 queued · 24 slots");
});
