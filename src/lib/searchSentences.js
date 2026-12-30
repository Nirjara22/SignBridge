import sentences from "@/data/isl-sentences.json";

/**
 * Normalize text for exact sentence matching:
 * - Removes zero-width space characters (\u200B, \uFEFF) present in some Excel cells
 * - Trims leading and trailing whitespace
 * - Collapses repeated spaces into a single space
 * - Converts English letters to lowercase
 */
export function normalizeSentence(text) {
  return String(text || "")
    .replace(/[\u200B\uFEFF]/g, "")
    .trim()
    .toLowerCase()
    .replace(/\s+/g, " ");
}

/**
 * Search the dataset for an exact normalized match in the chosen language.
 * Returns the matching record object or null if no match exists.
 */
export function findMatchingSentence(query, language) {
  const normalizedQuery = normalizeSentence(query);
  if (!normalizedQuery) {
    return null;
  }

  const field = language === "Marathi" ? "marathi" : "english";

  return (
    sentences.find(
      (record) => normalizeSentence(record[field]) === normalizedQuery
    ) || null
  );
}
