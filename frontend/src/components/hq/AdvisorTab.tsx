import { useCallback, useEffect, useState } from "react";
import { useOps } from "../../ops/context";
import { RIVERS, riverByKey } from "../../ops/model";
import { StressTestPanel } from "../StressTestPanel";
import { HqHeader } from "./ui";

export function AdvisorTab() {
  const { filter, setFilter, regions, bundles, focusNodeId } = useOps();

  const resolvedFromFilter =
    filter === "all" ? RIVERS[0].regionId : (riverByKey(filter)?.regionId ?? RIVERS[0].regionId);

  const [regionId, setRegionId] = useState<string>(resolvedFromFilter);
  const [scenario, setScenario] = useState<"baseline" | "optimistic">("baseline");

  useEffect(() => {
    if (filter !== "all") {
      const next = riverByKey(filter)?.regionId;
      if (next) setRegionId(next);
    }
  }, [filter]);

  const handleSwitchRegion = useCallback(
    (rid: string) => {
      setRegionId(rid);
      const river = RIVERS.find((r) => r.regionId === rid);
      if (river && riverByKey(filter)?.regionId !== rid) {
        setFilter(river.key);
      }
    },
    [filter, setFilter]
  );

  const regionName =
    bundles[regionId]?.region?.name ??
    regions.find((r) => r.region_id === regionId)?.name ??
    regionId;

  return (
    <div className="hq-page" data-testid="tab-advisor">
      <HqHeader title="ИИ-советчик и What-If" />
      <div className="advisor-workspace" style={{ minWidth: 0, maxWidth: "100%", overflowX: "clip" }}>
        <StressTestPanel
          regionId={regionId}
          regionName={regionName}
          scenario={scenario}
          onChangeScenario={setScenario}
          onSwitchRegion={handleSwitchRegion}
          selectedNodeId={focusNodeId}
        />
      </div>
    </div>
  );
}
