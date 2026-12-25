// Match the server's dollar syntax. Keep every calculation in integer cents.
export function cents(value) {
  const text = value.trim();
  if (!text) return null;
  if (!/^(?:[0-9]{1,16}(?:\.[0-9]{0,2})?|\.[0-9]{1,2})$/.test(text)) return undefined;
  const [whole, fraction = ""] = text.split(".");
  return BigInt(whole + fraction.padEnd(2, "0"));
}

export function currencyCents(value) {
  const text = value.trim();
  if (!text) return null;
  const number = text.replace(/^\$\s*/, "");
  if (!number || (number.includes(",") && !/^[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{0,2})?$/.test(number))) {
    return undefined;
  }
  return cents(number.replaceAll(",", ""));
}

export function dollars(value) {
  if (value == null) return "—";
  return "$" + (value / 100n).toLocaleString("en-US") + "." + String(value % 100n).padStart(2, "0");
}
