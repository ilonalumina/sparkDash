import { act } from "react";
import { expect, it, vi } from "vitest";
import { render } from "../../testing/render";
import { makeSpark } from "../../testing/fixtures";
import { LlmPanel } from "./LlmPanel";

vi.mock("./LlmTokenTotals", () => ({ LlmTokenTotals: () => null }));
vi.mock("./LlmDailyChart", () => ({ LlmDailyChart: () => null }));
vi.mock("./LlmTrendChart", () => ({ LlmTrendChart: () => null }));

const ds41 = (requestsRunning: number) => ({
  ...makeSpark().metrics.llm[0],
  backend: "ds41" as const, generationTps: 0, prefillTps: 0, requestsRunning, requestsWaiting: 0, slotsActive: requestsRunning, slotsTotal: 0,
});

it("shows no prefill figure, and is idle only when no request is running", () => {
  const { container, root } = render(<LlmPanel llm={ds41(1)} sparkId="fixture" llmPort={8080} />);
  expect(container.textContent).toContain("ds41-serve · :8080");
  expect(container.textContent).toContain("Not measured live");
  expect(container.querySelector("[data-llm-idle]")).toBeNull();
  act(() => root.render(<LlmPanel llm={ds41(0)} sparkId="fixture" llmPort={8080} />));
  expect(container.querySelector("[data-llm-idle]")).not.toBeNull();
});
