import {
  Bell,
  Bot,
  ClipboardList,
  Globe,
  History,
  LayoutDashboard,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Ship,
  SlidersHorizontal,
  Sun,
  TrendingUp,
  type LucideIcon,
} from "lucide-react";
import type { HqTab, View } from "../../ops/model";
import { BrandMark } from "./BrandMark";

export const HQ_TAB_META: Record<HqTab, { label: string; icon: LucideIcon }> = {
  overview: { label: "Сводка", icon: LayoutDashboard },
  alerts: { label: "Центр угроз", icon: Bell },
  forecast: { label: "Прогноз рек", icon: TrendingUp },
  optimization: { label: "Оптимизация плана", icon: SlidersHorizontal },
  advisor: { label: "Стресс-тест и ИИ", icon: Bot },
  monitoring: { label: "Поставки и флот", icon: Ship },
  retro: { label: "Эффект за сезон", icon: History },
  journal: { label: "Журнал решений", icon: ClipboardList },
};

export interface HqNavGroup {
  id: HqTab;
  label: string;
  shortLabel: string;
  hint: string;
  icon: LucideIcon;
  tabs: HqTab[];
}

export const HQ_NAV_GROUPS: HqNavGroup[] = [
  {
    id: "overview",
    label: "Сводка и угрозы",
    shortLabel: "Сводка",
    hint: "KPI и активные риски",
    icon: LayoutDashboard,
    tabs: ["overview", "alerts"],
  },
  {
    id: "forecast",
    label: "Прогноз рек",
    shortLabel: "Прогноз",
    hint: "Глубины, осадка, лёд",
    icon: TrendingUp,
    tabs: ["forecast"],
  },
  {
    id: "optimization",
    label: "План и What-If",
    shortLabel: "План",
    hint: "Оптимизатор и ИИ-советчик",
    icon: SlidersHorizontal,
    tabs: ["optimization", "advisor"],
  },
  {
    id: "monitoring",
    label: "Логистика и итоги",
    shortLabel: "Флот",
    hint: "Флот, ретро, журнал",
    icon: Ship,
    tabs: ["monitoring", "retro", "journal"],
  },
];

export function hqGroupForTab(tab: HqTab): HqNavGroup {
  return HQ_NAV_GROUPS.find((g) => g.tabs.includes(tab)) ?? HQ_NAV_GROUPS[0];
}

export function SideNav({
  view,
  tab,
  collapsed,
  onToggle,
  onView,
  onTab,
  openAlerts,
  theme,
  onToggleTheme,
}: {
  view: View;
  tab: HqTab;
  collapsed: boolean;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onToggle: () => void;
  onView: (v: View) => void;
  onTab: (t: HqTab) => void;
  openAlerts: number;
}) {
  return (
    <nav className={`sidenav ${collapsed ? "is-collapsed" : ""}`} aria-label="Навигация" data-testid="sidenav" data-collapsed={collapsed}>
      <div className="sidenav-head">
        <span className="sidenav-logo" aria-hidden="true">
          <BrandMark />
        </span>
        {!collapsed && (
          <span className="sidenav-brand">
            <strong>Северный завоз</strong>
          </span>
        )}
        <button
          type="button"
          className="ui-icon-btn sidenav-theme"
          onClick={onToggleTheme}
          aria-label={theme === "light" ? "Тёмная тема" : "Светлая тема"}
          title={theme === "light" ? "Тёмная тема" : "Светлая тема"}
          data-testid="theme-toggle"
        >
          {theme === "light" ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
        </button>
        <button
          type="button"
          className="ui-icon-btn sidenav-toggle"
          onClick={onToggle}
          aria-label={collapsed ? "Развернуть меню" : "Свернуть меню"}
          title={collapsed ? "Развернуть меню" : "Свернуть меню"}
          data-testid="sidenav-toggle"
        >
          {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
        </button>
      </div>

      <div className="sidenav-group" role="group" aria-label="Экраны">
        <button
          type="button"
          className={`sidenav-item ${view === "geo" ? "is-active" : ""}`}
          aria-current={view === "geo" ? "page" : undefined}
          onClick={() => onView("geo")}
          title="Геоинформационный центр"
          data-testid="nav-geo"
        >
          <Globe size={18} aria-hidden="true" />
          {!collapsed && <span>Карта и мониторинг</span>}
          <span className="sidenav-mob-label">Карта</span>
        </button>
        <button
          type="button"
          className={`sidenav-item ${view === "hq" ? "is-active" : ""}`}
          aria-current={view === "hq" ? "page" : undefined}
          onClick={() => onView("hq")}
          title="Оперативный штаб"
          data-testid="nav-hq"
        >
          <LayoutDashboard size={18} aria-hidden="true" />
          {!collapsed && <span>Оперативный штаб</span>}
        </button>
      </div>

      <div className="sidenav-sep" />
      {!collapsed && <div className="sidenav-caption">Разделы штаба</div>}
      <div className="sidenav-group" role="tablist" aria-label="Разделы штаба" aria-orientation="vertical">
        {HQ_NAV_GROUPS.map((g) => {
          const Icon = g.icon;
          const active = view === "hq" && g.tabs.includes(tab);
          return (
            <button
              key={g.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`sidenav-item sidenav-sub sidenav-pillar ${active ? "is-active" : ""}`}
              onClick={() => onTab(g.id)}
              title={`${g.label} — ${g.hint}`}
              data-tab={g.id}
              data-testid={`nav-tab-${g.id}`}
            >
              <Icon size={17} aria-hidden="true" />
              <span className="sidenav-mob-label">{g.shortLabel}</span>
              {!collapsed && (
                <span className="sidenav-pillar-text">
                  <span className="sidenav-pillar-title">{g.label}</span>
                  <span className="sidenav-pillar-hint">{g.hint}</span>
                </span>
              )}
              {g.id === "overview" && openAlerts > 0 && (
                <span className="sidenav-count tnum" aria-label={`Открытых угроз: ${openAlerts}`}>
                  {openAlerts}
                </span>
              )}
            </button>
          );
        })}
      </div>
    </nav>
  );
}
