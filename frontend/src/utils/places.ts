/**
 * Port and limiting-shoal labels drawn by MapLibre itself. The style declares no glyph server,
 * so every glyph is rasterised locally from the bundled Inter font (100% offline).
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

const LABEL_FONT = ["Inter Variable SemiBold", "Inter Variable"];
const MASK_IMAGE = "node-label-mask";

export const PLACE_SOURCE = "place-labels-geo";

export function placeSource(): maplibregl.GeoJSONSourceSpecification {
  return { type: "geojson", data: { type: "FeatureCollection", features: [] } };
}

export function placeLayers(): maplibregl.LayerSpecification[] {
  const text = {
    "text-font": LABEL_FONT,
    "text-max-width": 14,
    "text-padding": 6,
    // Labels never drop out when they overlap: the dispatcher always sees every name
    "text-allow-overlap": true,
    "text-ignore-placement": true,
  };
  // Thick, slightly soft halo: the labels sit on busy satellite imagery
  const halo = { "text-halo-width": 2, "text-halo-blur": 0.4 };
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
        "text-size": ["interpolate", ["linear"], ["zoom"], 4.6, 13.5, 10, 15.5],
        "text-letter-spacing": 0.05,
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
        "text-size": ["interpolate", ["linear"], ["zoom"], 3.9, 16, 9, 17],
        "text-variable-anchor": ["top", "bottom", "left", "right"],
        "text-radial-offset": 1.05,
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
        "text-size": 13.5,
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
      // Covers the dot, the label pill and the «!» pin above it, with a little air around
      layout: { "icon-image": MASK_IMAGE, "icon-anchor": "left", "icon-offset": [-18, -19], "icon-allow-overlap": true, "icon-padding": 2 },
    },
  ];
}

/** Registers the mask image and waits for the label font before the first glyph is rasterised. */
export async function preparePlaceLabels(map: maplibregl.Map): Promise<void> {
  if (!map.hasImage(MASK_IMAGE)) {
    // Footprint of a node marker at 18 px: dot + name + depth, plus the alert pin above
    // (from 40 px above the point to 10 px below it, so a port label can still sit right under the dot)
    map.addImage(MASK_IMAGE, { width: 300, height: 62, data: new Uint8Array(300 * 62 * 4) });
  }
  try {
    await document.fonts?.load('600 24px "Inter Variable"', "Нижняя Тунгуска");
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
    // A node that stands at the port (its full name carries the port, e.g. «Бар р. Яна / Нижнеянск»)
    // already labels the place: a second label right next to it would only collide
    const named = nodes.some((n) => n.node_name.includes(port.name));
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
