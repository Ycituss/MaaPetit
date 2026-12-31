import h83Map from '@/assets/starsea/h83-map.webp';
import h84Map from '@/assets/starsea/h84-map.webp';
import t31Map from '@/assets/starsea/t31-map.webp';
import pinCrop from '@/assets/starsea/pin-crop.webp';
import pinFish from '@/assets/starsea/pin-fish.webp';
import pinInsect from '@/assets/starsea/pin-insect.webp';
import pinOre from '@/assets/starsea/pin-ore.webp';
import pinPlay from '@/assets/starsea/pin-play.webp';
import pinRiverFish from '@/assets/starsea/pin-riverfish.webp';
import pinSeaFish from '@/assets/starsea/pin-seafish.webp';
import pinShore from '@/assets/starsea/pin-shore.webp';
import pinSpecialty from '@/assets/starsea/pin-specialty.webp';

export interface StarseaPinCoord {
  xPct: number;
  yPct: number;
}

export interface StarseaRegionOptionBConfig {
  mapSrc: string;
  aspectRatio: readonly [number, number];
  /** Approximate visual center of the region station marker (percentage of aspect-locked stage). */
  station: StarseaPinCoord;
  /** Exact Gameta-gg coordinates keyed by Obsyc islet.id (36/36 regular islets). */
  points: Readonly<Record<string, StarseaPinCoord>>;
}

export const STARSEA_PIN_BY_TYPE: Readonly<Record<string, string>> = {
  ore: pinOre,
  specialty: pinSpecialty,
  crop: pinCrop,
  seaFish: pinSeaFish,
  riverFish: pinRiverFish,
  insect: pinInsect,
  shore: pinShore,
  play: pinPlay,
  fish: pinFish,
};

export function getStarseaPinSrc(type: string): string {
  return STARSEA_PIN_BY_TYPE[type] ?? pinSpecialty;
}

export const STARSEA_OPTION_B_REGIONS: Readonly<Record<string, StarseaRegionOptionBConfig>> = {
  'hexia-h83': {
    mapSrc: h83Map,
    aspectRatio: [479, 459],
    station: { xPct: 48.5, yPct: 50.0 },
    points: {
      'ashen-ore': { xPct: 54.98, yPct: 56.27 },
      'night-bamboo': { xPct: 47.74, yPct: 75.23 },
      garlic: { xPct: 30.16, yPct: 74.69 },
      'campfire-tales': { xPct: 17.23, yPct: 58.0 },
      'lakebend-luca': { xPct: 55.08, yPct: 37.31 },
      seaside: { xPct: 24.47, yPct: 47.65 },
      goldenfields: { xPct: 68.31, yPct: 45.5 },
      heartsea: { xPct: 71.83, yPct: 62.74 },
      'garden-shrub': { xPct: 65.32, yPct: 80.42 },
      'braided-streams': { xPct: 41.45, yPct: 42.64 },
      'wanderer-s-cabin': { xPct: 73.14, yPct: 22.44 },
      'sandy-haven': { xPct: 22.67, yPct: 34.72 },
    },
  },
  'taffeh-t31': {
    mapSrc: t31Map,
    aspectRatio: [464, 452],
    station: { xPct: 48.5, yPct: 46.0 },
    points: {
      orevale: { xPct: 54.31, yPct: 41.94 },
      oceangaze: { xPct: 47.73, yPct: 22.59 },
      'dragon-fruit-village': { xPct: 32.55, yPct: 24.53 },
      harborside: { xPct: 19.9, yPct: 40.25 },
      'fenced-yard-luca': { xPct: 47.61, yPct: 63.36 },
      cascade: { xPct: 27.11, yPct: 53.1 },
      'cacti-vating': { xPct: 68.99, yPct: 49.6 },
      'night-market': { xPct: 70.63, yPct: 34.66 },
      'bluehole-cliffs': { xPct: 41.28, yPct: 54.53 },
      'sunward-steps': { xPct: 66.33, yPct: 22.07 },
      'pot-garden': { xPct: 73.03, yPct: 71.68 },
      claypot: { xPct: 17.12, yPct: 59.47 },
    },
  },
  'hexia-h84': {
    mapSrc: h84Map,
    aspectRatio: [598, 484],
    station: { xPct: 51.0, yPct: 56.0 },
    points: {
      orewealth: { xPct: 57.76, yPct: 32.62 },
      berry: { xPct: 66.9, yPct: 59.47 },
      glasswater: { xPct: 54.22, yPct: 71.62 },
      'windmill-cove': { xPct: 48.22, yPct: 86.2 },
      gardenwalk: { xPct: 69.76, yPct: 74.17 },
      lakeheart: { xPct: 38.19, yPct: 77.09 },
      'bamboo-brook': { xPct: 25.02, yPct: 65.79 },
      'night-gardenia': { xPct: 21.48, yPct: 55.1 },
      nightmoor: { xPct: 47.42, yPct: 44.84 },
      'boardwalk-maze-luca': { xPct: 65.28, yPct: 46.44 },
      'dragonfly-night': { xPct: 38.66, yPct: 59.55 },
      fjord: { xPct: 81.73, yPct: 65.3 },
    },
  },
};
