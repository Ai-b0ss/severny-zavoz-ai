import { useEffect, useMemo, useRef, useState } from "react";
import { Compass, Layers, MapPin, Search, SlidersHorizontal, Zap } from "lucide-react";
import type { ForecastNode, RegionItem } from "../api/client";

/** Window event that asks the map to rise to the Arctic globe overview. */
export const GLOBE_OVERVIEW_EVENT = "severny:globe-overview";

export interface QuickJumpAction {
  id: string;
  group: "Регионы" | "Стресс-пресеты жюри" | "Лимитирующие узлы" | "Разделы";
  label: string;
  detail: string;
  keywords: string;
  run: () => void;
}

interface QuickJumpModalProps {
  open: boolean;
  onClose: () => void;
  regions: RegionItem[];
  nodes: ForecastNode[];
  onSelectRegion: (rid: string) => void;
  onSelectNode: (node: ForecastNode) => void;
  onSelectTab: (tab: "forecast" | "reroute" | "stress" | "compare" | "contract") => void;
  onApplyPreset: (presetId: "storm_yana_30" | "lowwater_evenkia_20" | "no_lighterage" | "reset_default") => void;
  onOpenDropIn?: () => void;
}

export function QuickJumpModal({
  open,
  onClose,
  regions,
  nodes,
  onSelectRegion,
  onSelectNode,
  onSelectTab,
  onApplyPreset,
  onOpenDropIn,
}: QuickJumpModalProps) {
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const items = useMemo<QuickJumpAction[]>(() => {
    const out: QuickJumpAction[] = [];

    for (const r of regions) {
      out.push({
        id: `region-${r.region_id}`,
        group: "Регионы",
        label: r.short_name,
        detail: `${r.name} · реки: ${r.rivers.join(", ")}`,
        keywords: `${r.region_id} ${r.name} ${r.short_name} ${r.rivers.join(" ")}`.toLowerCase(),
        run: () => onSelectRegion(r.region_id),
      });
    }
    out.push({
      id: "globe-overview",
      group: "Регионы",
      label: "Глобус Арктики (обзор)",
      detail: "3D-глобус со всеми бассейнами · колесо мыши — обратно в 2D-карту",
      keywords: "глобус арктика обзор мир весь globe earth".toLowerCase(),
      run: () => window.dispatchEvent(new CustomEvent(GLOBE_OVERVIEW_EVENT)),
    });

    out.push(
      {
        id: "preset-storm-yana",
        group: "Стресс-пресеты жюри",
        label: "Шторм Яны −30 см",
        detail: "Якутия · падение воды −30 см · шторм вкл · пересчёт 411-ФЗ MILP",
        keywords: "шторм яна яны -30 стресс пресет якутия".toLowerCase(),
        run: () => onApplyPreset("storm_yana_30"),
      },
      {
        id: "preset-lowwater-evenkia",
        group: "Стресс-пресеты жюри",
        label: "Межень Эвенкии −20 см",
        detail: "Эвенкия · Нижняя Тунгуска · спад −20 см · без шторма · пересчёт 411-ФЗ MILP",
        keywords: "межень эвенкия эвенкии -20 тунгуска стресс пресет".toLowerCase(),
        run: () => onApplyPreset("lowwater_evenkia_20"),
      },
      {
        id: "preset-no-lighterage",
        group: "Стресс-пресеты жюри",
        label: "Без лихтеровки (стресс-тест)",
        detail: "Отключить паузку/баржи и оценить скачок авиамоста",
        keywords: "без лихтеровки паузка баржи стресс авиа".toLowerCase(),
        run: () => onApplyPreset("no_lighterage"),
      },
      {
        id: "preset-reset",
        group: "Стресс-пресеты жюри",
        label: "Сброс параметров (Осторожный 14 сут)",
        detail: "Вернуть 0 см спад, 14 сут, лихтеровка и зимник включены",
        keywords: "сброс дефолт осторожный 14".toLowerCase(),
        run: () => onApplyPreset("reset_default"),
      }
    );

    for (const n of nodes) {
      out.push({
        id: `node-${n.node_id}`,
        group: "Лимитирующие узлы",
        label: n.node_name,
        detail: `${n.limiting_shoal} · прогноз ${n.forecast_min_depth_cm} см · риск ${Math.round(n.disruption_probability * 100)}%`,
        keywords: `${n.node_id} ${n.node_name} ${n.river} ${n.limiting_shoal}`.toLowerCase(),
        run: () => {
          onSelectNode(n);
          onSelectTab("forecast");
        },
      });
    }

    const tabs: Array<{ id: "forecast" | "reroute" | "stress" | "compare" | "contract"; label: string; detail: string }> = [
      { id: "forecast", label: "Вкладка: Прогноз и ДЗЗ", detail: "Гидрограф p10–p90, профиль УКЦ, Sentinel-2" },
      { id: "reroute", label: "Вкладка: 411-ФЗ и MILP", detail: "HiGHS MILP, теневые цены ₽/см, журнал HITL" },
      { id: "stress", label: "Вкладка: Стресс-тест / What-If Советник", detail: "Ползунки глубины, ледостава, авиа + диалоговый советник HiGHS MILP" },
      { id: "compare", label: "Вкладка: Ретроспектива 2026", detail: "57 рейсов Эвенкии, устойчивость MILP, матрица 4×5" },
      { id: "contract", label: "Вкладка: Контракт и Паспорт А4", detail: "Shadow Mode, валидатор JSON, печать паспорта" },
    ];
    for (const t of tabs) {
      out.push({
        id: `tab-${t.id}`,
        group: "Разделы",
        label: t.label,
        detail: t.detail,
        keywords: `${t.id} ${t.label} ${t.detail}`.toLowerCase(),
        run: () => onSelectTab(t.id),
      });
    }

    if (onOpenDropIn) {
      out.push({
        id: "action-dropin-region",
        group: "Регионы",
        label: "+ Подключить 3-й регион (Колыма / JSON)",
        detail: "Загрузка Колымского бассейна в 1 клик или произвольного JSON без правки кода",
        keywords: "3 регион колыма json загрузить drop-in бассейн зырянка черский".toLowerCase(),
        run: onOpenDropIn,
      });
    }

    return out;
  }, [regions, nodes, onSelectRegion, onSelectNode, onSelectTab, onApplyPreset, onOpenDropIn]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (it) =>
        it.label.toLowerCase().includes(q) ||
        it.detail.toLowerCase().includes(q) ||
        it.keywords.includes(q) ||
        it.group.toLowerCase().includes(q)
    );
  }, [items, query]);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setActiveIdx(0);
    const t = setTimeout(() => inputRef.current?.focus(), 10);
    return () => clearTimeout(t);
  }, [open]);

  useEffect(() => {
    setActiveIdx((prev) => Math.max(0, Math.min(prev, Math.max(0, filtered.length - 1))));
  }, [filtered.length]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIdx((prev) => (filtered.length ? (prev + 1) % filtered.length : 0));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIdx((prev) => (filtered.length ? (prev - 1 + filtered.length) % filtered.length : 0));
      } else if (e.key === "Enter" && filtered[activeIdx]) {
        e.preventDefault();
        filtered[activeIdx].run();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, filtered, activeIdx, onClose]);

  if (!open) return null;

  const iconForGroup = (g: QuickJumpAction["group"]) => {
    if (g === "Регионы") return <Compass size={14} />;
    if (g === "Стресс-пресеты жюри") return <Zap size={14} />;
    if (g === "Лимитирующие узлы") return <MapPin size={14} />;
    if (g === "Разделы") return <Layers size={14} />;
    return <SlidersHorizontal size={14} />;
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Быстрый переход и стресс-пресеты (Ctrl+K)"
      data-testid="quickjump-dialog"
      onClick={onClose}
    >
      <div className="quickjump-modal" onClick={(e) => e.stopPropagation()}>
        <div className="quickjump-input-row">
          <Search size={15} style={{ color: "var(--text-muted)", flexShrink: 0 }} />
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-controls="quickjump-listbox"
            aria-activedescendant={filtered[activeIdx] ? `qj-${filtered[activeIdx].id}` : undefined}
            className="quickjump-input"
            placeholder="Перейти к региону, перекату, вкладке или стресс-пресету…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <kbd className="kbd-hint mono">ESC</kbd>
        </div>

        <div id="quickjump-listbox" role="listbox" className="quickjump-list">
          {filtered.length === 0 ? (
            <div className="quickjump-empty">Ничего не найдено по запросу «{query}».</div>
          ) : (
            filtered.map((item, idx) => (
              <button
                key={item.id}
                id={`qj-${item.id}`}
                type="button"
                role="option"
                aria-selected={idx === activeIdx}
                className={`quickjump-item ${idx === activeIdx ? "active" : ""}`}
                onMouseEnter={() => setActiveIdx(idx)}
                onFocus={() => setActiveIdx(idx)}
                onClick={() => {
                  item.run();
                  onClose();
                }}
              >
                <span className="quickjump-icon">{iconForGroup(item.group)}</span>
                <span className="quickjump-body">
                  <span className="quickjump-label">{item.label}</span>
                  <span className="quickjump-detail">{item.detail}</span>
                </span>
                <span className="quickjump-group">{item.group}</span>
              </button>
            ))
          )}
        </div>

        <div className="quickjump-foot mono">
          <span>Вверх / вниз — выбор</span>
          <span>Enter выполнить</span>
          <span>Esc закрыть</span>
        </div>
      </div>
    </div>
  );
}
