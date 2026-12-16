/** `n` bytes in a unit a person reads: B, kB, MB or GB, decimal (as file
 * managers count them), one decimal place below 10. */
export function formatBytes(n: number): string {
  const units = ["B", "kB", "MB", "GB", "TB"];
  let value = n, unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit++;
  }
  return `${unit === 0 || value >= 10 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

/** `ms` as a person reads a duration: seconds under two minutes, minutes
 * under two hours, hours and minutes past that. */
export function formatDuration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 120) return `${s} s`;
  const m = Math.round(s / 60);
  if (m < 120) return `${m} min`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** `nm` nanometres as a person reads a length: nm below a micrometre, then
 * µm, then mm, three significant digits at most ("512 nm", "4.1 µm", "1.25 mm"). */
export function formatLength(nm: number): string {
  const [value, unit] = nm < 1e3 ? [nm, "nm"] : nm < 1e6 ? [nm / 1e3, "µm"] : [nm / 1e6, "mm"];
  return `${Number(value.toPrecision(3))} ${unit}`;
}

export function count(n: number): string {
  return n.toLocaleString("en-US");
}

/** `YYYYmmdd-HHMMSS`, local time, as the server stamps volume ids and run directories. */
export function stamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}
