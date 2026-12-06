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
  overview: { label: "Обзор", icon: LayoutDashboard },
  alerts: { label: "Центр угроз", icon: Bell },
  forecast: { label: "ML-прогнозы", icon: TrendingUp },
  optimization: { label: "Оптимизация", icon: SlidersHorizontal },
  advisor: { label: "ИИ-советчик", icon: Bot },
  monitoring: { label: "Мониторинг логистики", icon: Ship },
  retro: { label: "Ретроспектива", icon: History },
  journal: { label: "Журнал действий", icon: ClipboardList },
};

const TAB_ORDER: HqTab[] = ["overview", "alerts", "forecast", "optimization", "advisor", "monitoring", "retro", "journal"];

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
        {/* Left of «Свернуть меню»; in the collapsed (vertical) menu it sits below it */}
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
          {!collapsed && <span>Геоинформационный центр</span>}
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
        {TAB_ORDER.map((t) => {
          const { label, icon: Icon } = HQ_TAB_META[t];
          const active = view === "hq" && tab === t;
          return (
            <button
              key={t}
              type="button"
              role="tab"
              aria-selected={active}
              className={`sidenav-item sidenav-sub ${active ? "is-active" : ""}`}
              onClick={() => onTab(t)}
              title={label}
              data-tab={t}
              data-testid={`nav-tab-${t}`}
            >
              <Icon size={17} aria-hidden="true" />
              {!collapsed && <span>{label}</span>}
              {t === "alerts" && openAlerts > 0 && (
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
