import { Fragment, useState, type ReactNode } from "react";
import {
  flexRender,
  getCoreRowModel,
  getExpandedRowModel,
  getFilteredRowModel,
  getSortedRowModel,
  useReactTable,
  type ColumnDef,
  type SortingState,
} from "@tanstack/react-table";
import { ChevronDown, ChevronRight, ChevronsUpDown, ChevronUp, Search } from "lucide-react";

/** Shared table: global search, sortable headers, optional row expansion; filters live above it. */
export function DataTable<T>({
  data,
  columns,
  searchPlaceholder = "Поиск",
  renderDetail,
  initialSort = [],
  toolbar,
  testId,
  empty = "Нет записей",
  getRowId,
}: {
  data: T[];
  columns: ColumnDef<T, unknown>[];
  searchPlaceholder?: string;
  renderDetail?: (row: T) => ReactNode;
  initialSort?: SortingState;
  toolbar?: ReactNode;
  testId?: string;
  empty?: string;
  getRowId?: (row: T, index: number) => string;
}) {
  const [sorting, setSorting] = useState<SortingState>(initialSort);
  const [globalFilter, setGlobalFilter] = useState("");
  const [expanded, setExpanded] = useState({});
  const table = useReactTable({
    data,
    columns,
    state: { sorting, globalFilter, expanded },
    onSortingChange: setSorting,
    onGlobalFilterChange: setGlobalFilter,
    onExpandedChange: setExpanded,
    getRowId,
    getRowCanExpand: () => Boolean(renderDetail),
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
    getExpandedRowModel: getExpandedRowModel(),
    globalFilterFn: "includesString",
  });
  const rows = table.getRowModel().rows;
  const colCount = table.getVisibleLeafColumns().length + (renderDetail ? 1 : 0);
  return (
    <div className="dt" data-testid={testId}>
      <div className="dt-toolbar">
        <label className="dt-search">
          <Search size={14} aria-hidden="true" />
          <input
            type="search"
            value={globalFilter}
            onChange={(e) => setGlobalFilter(e.target.value)}
            placeholder={searchPlaceholder}
            aria-label={searchPlaceholder}
          />
        </label>
        {toolbar}
        <span className="dt-count tnum">{rows.length} из {data.length}</span>
      </div>
      <div className="dt-mobile-sort">
        <select
          className="ui-select"
          aria-label="Сортировка"
          value={sorting[0]?.id ?? ""}
          onChange={(e) => setSorting(e.target.value ? [{ id: e.target.value, desc: false }] : [])}
        >
          <option value="">Без сортировки</option>
          {table.getVisibleLeafColumns().filter((c) => c.getCanSort()).map((c) => (
            <option key={c.id} value={c.id}>По полю «{String(c.columnDef.header)}»</option>
          ))}
        </select>
        <button
          type="button"
          className="ui-btn"
          disabled={!sorting.length}
          aria-label={sorting[0]?.desc ? "Сортировать по возрастанию" : "Сортировать по убыванию"}
          onClick={() => setSorting(([first]) => [{ ...first, desc: !first.desc }])}
        >
          {sorting[0]?.desc ? <ChevronDown size={18} /> : <ChevronUp size={18} />}
        </button>
      </div>
      <div className="dt-scroll">
        <table>
          <thead>
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {renderDetail && <th scope="col" className="dt-exp-col" aria-label="Детали" />}
                {hg.headers.map((h) => {
                  const sorted = h.column.getIsSorted();
                  const canSort = h.column.getCanSort();
                  return (
                    <th scope="col" key={h.id} aria-sort={sorted === "asc" ? "ascending" : sorted === "desc" ? "descending" : undefined}>
                      {canSort ? (
                        <button type="button" className="dt-sort" onClick={h.column.getToggleSortingHandler()}>
                          {flexRender(h.column.columnDef.header, h.getContext())}
                          {sorted === "asc" ? <ChevronUp size={13} /> : sorted === "desc" ? <ChevronDown size={13} /> : <ChevronsUpDown size={13} className="dt-sort-idle" />}
                        </button>
                      ) : (
                        flexRender(h.column.columnDef.header, h.getContext())
                      )}
                    </th>
                  );
                })}
              </tr>
            ))}
          </thead>
          <tbody>
            {rows.length === 0 && (
              <tr>
                <td colSpan={colCount} className="dt-empty">
                  {empty}
                </td>
              </tr>
            )}
            {rows.map((row) => (
              <Fragment key={row.id}>
                <tr className={row.getIsExpanded() ? "is-expanded" : ""}>
                  {renderDetail && (
                    <td className="dt-exp-col">
                      <button
                        type="button"
                        className="dt-exp-btn"
                        onClick={row.getToggleExpandedHandler()}
                        aria-expanded={row.getIsExpanded()}
                        aria-label={row.getIsExpanded() ? "Свернуть детали" : "Раскрыть детали"}
                      >
                        {row.getIsExpanded() ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                      </button>
                    </td>
                  )}
                  {row.getVisibleCells().map((cell) => (
                    <td key={cell.id} data-field={cell.column.id} data-label={String(cell.column.columnDef.header)}>
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  ))}
                </tr>
                {row.getIsExpanded() && renderDetail && (
                  <tr className="dt-detail">
                    <td colSpan={colCount}>{renderDetail(row.original)}</td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
