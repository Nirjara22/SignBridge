"use client";

import { useState } from "react";
import sentences from "@/data/isl-sentences.json";
import { normalizeSentence } from "@/lib/searchSentences";
import styles from "./ExploreSentences.module.css";

export default function ExploreSentences({ onSelectSentence }) {
  const [filterText, setFilterText] = useState("");
  const [selectedLanguage, setSelectedLanguage] = useState("English");

  const normalizedFilter = normalizeSentence(filterText);

  const filteredSentences = normalizedFilter
    ? sentences.filter((record) => {
        const matchesEnglish = normalizeSentence(record.english).includes(
          normalizedFilter
        );
        const matchesMarathi = normalizeSentence(record.marathi).includes(
          normalizedFilter
        );
        const matchesGloss = normalizeSentence(record.islGloss).includes(
          normalizedFilter
        );
        const matchesNumber = String(record.srNo) === normalizedFilter;

        return (
          matchesEnglish || matchesMarathi || matchesGloss || matchesNumber
        );
      })
    : sentences;

  return (
    <section className={styles.section} aria-labelledby="explore-heading">
      <div className={styles.header}>
        <div className={styles.titleBlock}>
          <span className={styles.datasetBadge}>
            Current dataset &bull; {sentences.length} supported sentences
          </span>
          <h2 id="explore-heading" className={styles.title}>
            Explore Available Sentences
          </h2>
          <p className={styles.description}>
            Try these sentences to see their corresponding Indian Sign Language
            videos.
          </p>
        </div>
      </div>

      {/* Filter and language toolbar */}
      <div className={styles.toolbar}>
        <div className={styles.searchGroup}>
          <label htmlFor="explore-filter" className={styles.srOnly}>
            Filter available sentences
          </label>
          <input
            id="explore-filter"
            type="search"
            value={filterText}
            onChange={(event) => setFilterText(event.target.value)}
            placeholder="Filter by English, Marathi, gloss, or number..."
            className={styles.searchInput}
          />
          {filterText ? (
            <button
              type="button"
              onClick={() => setFilterText("")}
              className={styles.clearButton}
            >
              Clear
            </button>
          ) : null}
        </div>

        <div className={styles.langToggleGroup}>
          <span className={styles.toggleLabel}>Select in:</span>
          <div
            className={styles.toggleButtons}
            role="group"
            aria-label="Language to select when trying a sentence"
          >
            <button
              type="button"
              onClick={() => setSelectedLanguage("English")}
              className={`${styles.toggleButton} ${
                selectedLanguage === "English" ? styles.toggleActive : ""
              }`}
              aria-pressed={selectedLanguage === "English"}
            >
              English
            </button>
            <button
              type="button"
              onClick={() => setSelectedLanguage("Marathi")}
              className={`${styles.toggleButton} ${
                selectedLanguage === "Marathi" ? styles.toggleActive : ""
              }`}
              aria-pressed={selectedLanguage === "Marathi"}
            >
              Marathi
            </button>
          </div>
        </div>
      </div>

      <p className={styles.resultCount} aria-live="polite">
        Showing {filteredSentences.length} of {sentences.length} supported
        sentences. Selecting &ldquo;Try this sentence&rdquo; automatically
        selects <strong>{selectedLanguage}</strong> and chooses it in the
        dropdown above.
      </p>

      {/* Sentence cards grid */}
      {filteredSentences.length === 0 ? (
        <div className={styles.emptyState}>
          <p className={styles.emptyText}>
            No supported sentences match &ldquo;{filterText.trim()}&rdquo;. Try
            another keyword or clear the filter.
          </p>
        </div>
      ) : (
        <ul className={styles.grid}>
          {filteredSentences.map((record) => {
            const recordingLabel =
              record.videos.length === 1 ? "1 video" : `${record.videos.length} videos`;

            return (
              <li key={record.srNo} className={styles.card}>
                <div className={styles.cardMeta}>
                  <span className={styles.numberBadge}>#{record.srNo}</span>
                  <span className={styles.videoCount}>{recordingLabel}</span>
                </div>

                <div className={styles.texts}>
                  <p className={styles.sentenceRow}>
                    <span className={styles.langLabel}>English</span>
                    <span className={styles.englishText}>{record.english}</span>
                  </p>
                  <p className={styles.sentenceRow}>
                    <span className={styles.langLabel}>Marathi</span>
                    <span className={styles.marathiText}>{record.marathi}</span>
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => onSelectSentence(record, selectedLanguage)}
                  className={styles.tryButton}
                >
                  Try this sentence
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
