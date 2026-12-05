/**
 * Port and limiting-shoal labels drawn by MapLibre itself. The style declares no glyph server,
 * so every glyph is rasterised locally from the bundled Manrope font (100% offline).
 *
 * Collision protection: the HTML node markers are invisible to MapLibre's placement, so each
 * forecast node also gets a transparent "mask" symbol that keeps these labels out of its pill.
 */

import type maplibregl from "maplibre-gl";
import type { ForecastNode } from "../api/client";

const PORTS: { name: string; lon: number; lat: number; rank: number }[] = [
  { name: "Нижнеянск", lon: 136.14, lat: 71.442, rank: 1 },
  { name: "Усть-Куйга", lon: 135.55, lat: 70.004, rank: 1 },
  { name: "Чокурдах", lon: 147.9, lat: 70.62, rank: 2 },
  { name: "Белая Гора", lon: 146.19, lat: 68.537, rank: 1 },
  { name: "Тура", lon: 100.22, lat: 64.27, rank: 1 },
  { name: "Байкит", lon: 96.37, lat: 61.68, rank: 2 },
  { name: "Зырянка", lon: 150.89, lat: 65.74, rank: 1 },
  { name: "Среднеколымск", lon: 153.71, lat: 67.46, rank: 1 },
  { name: "Черский", lon: 161.33, lat: 68.75, rank: 1 },
];

const LABEL_FONT = ["Manrope Variable SemiBold", "Manrope Variable"];
const MASK_IMAGE = "node-label-mask";

export const PLACE_SOURCE = "place-labels-geo";

export function placeSource(): maplibregl.GeoJSONSourceSpecification {
  return { type: "geojson", data: { type: "FeatureCollection", features: [] } };
}

export function placeLayers(): maplibregl.LayerSpecification[] {
  const text = {
    "text-font": LABEL_FONT,
    "text-max-width": 14,
    "text-padding": 4,
    "text-allow-overlap": false,
    "text-ignore-placement": false,
  };
  const halo = { "text-halo-width": 1.5, "text-halo-blur": 0.3 };
  return [
    {
      id: "place-river-labels",
      type: "symbol",
      source: "rivers-target",
      minzoom: 4.6,
      layout: {
        ...text,
        "symbol-placement": "line",
        "symbol-spacing": 420,
        "text-field": ["get", "river_ru"],
        "text-size": ["interpolate", ["linear"], ["zoom"], 4.6, 11, 10, 13],
        "text-letter-spacing": 0.06,
        "text-max-angle": 30,
        "text-keep-upright": true,
      },
      paint: { ...halo, "text-opacity": 0.92 },
    },
    {
      id: "place-port-dots",
      type: "circle",
      source: PLACE_SOURCE,
      minzoom: 3.9,
      filter: ["==", ["get", "role"], "port"],
      paint: { "circle-radius": 2.8, "circle-stroke-width": 1.4 },
    },
    {
      id: "place-port-labels",
      type: "symbol",
      source: PLACE_SOURCE,
      minzoom: 3.9,
      filter: ["==", ["get", "role"], "port"],
      layout: {
        ...text,
        "text-field": ["get", "label"],
        "text-size": ["interpolate", ["linear"], ["zoom"], 3.9, 11, 9, 13],
        "text-variable-anchor": ["top", "bottom", "right", "left"],
        "text-radial-offset": 0.7,
        "symbol-sort-key": ["get", "rank"],
      },
      paint: halo,
    },
    {
      id: "place-shoal-labels",
      type: "symbol",
      source: PLACE_SOURCE,
      minzoom: 5.8,
      filter: ["==", ["get", "role"], "shoal"],
      layout: {
        ...text,
        "text-field": ["get", "label"],
        "text-size": 11,
        "text-variable-anchor": ["top", "bottom"],
        "text-radial-offset": 1.9,
      },
      paint: halo,
    },
    {
      id: "place-node-mask",
      type: "symbol",
      source: PLACE_SOURCE,
      filter: ["==", ["get", "role"], "mask"],
      layout: { "icon-image": MASK_IMAGE, "icon-anchor": "left", "icon-offset": [-8, 0], "icon-allow-overlap": true, "icon-padding": 0 },
    },
  ];
}

/** Registers the mask image and waits for the label font before the first glyph is rasterised. */
export async function preparePlaceLabels(map: maplibregl.Map): Promise<void> {
  if (!map.hasImage(MASK_IMAGE)) {
    // Roughly the footprint of a node marker pill
    map.addImage(MASK_IMAGE, { width: 170, height: 28, data: new Uint8Array(170 * 28 * 4) });
  }
  try {
    await document.fonts?.load('600 24px "Manrope Variable"', "Нижняя Тунгуска");
  } catch {
    /* the system sans-serif fallback is still legible */
  }
}

export function placeFeatures(nodes: ForecastNode[]): GeoJSON.FeatureCollection {
  const point = (lon: number, lat: number, properties: Record<string, unknown>): GeoJSON.Feature => ({
    type: "Feature",
    properties,
    geometry: { type: "Point", coordinates: [lon, lat] },
  });
  const features: GeoJSON.Feature[] = [];
  for (const port of PORTS) {
    // A node marker that already carries the port's name must not be repeated
    const named = nodes.some((n) => n.node_name.split("(")[0].split("/")[0].includes(port.name));
    if (!named) features.push(point(port.lon, port.lat, { role: "port", label: port.name, rank: port.rank }));
  }
  const seen = new Set<string>();
  for (const node of nodes) {
    features.push(point(node.lon, node.lat, { role: "mask" }));
    const shoal = node.limiting_shoal?.trim();
    if (shoal && !seen.has(shoal)) {
      seen.add(shoal);
      features.push(point(node.lon, node.lat, { role: "shoal", label: shoal }));
    }
  }
  return { type: "FeatureCollection", features };
}
