"use client";

import { useEffect, useId, useMemo, useRef, useState } from "react";
import sentences from "@/data/isl-sentences.json";
import { normalizeSentence } from "@/lib/searchSentences";
import styles from "./SentenceDropdown.module.css";

/**
 * Searchable dropdown listing each unique sentence from the dataset once.
 * Switches automatically between English (78) and Marathi (78).
 */
export default function SentenceDropdown({
  language,
  selectedSrNo,
  onSelectSentence,
  onClearSelection,
  error = "",
  errorId,
}) {
  const [isOpen, setIsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");

  const containerRef = useRef(null);
  const triggerRef = useRef(null);
  const searchInputRef = useRef(null);

  const labelId = useId();
  const listboxId = useId();

  // Deduplicate defensively by srNo so duplicate video takes never create duplicate options.
  const uniqueSentences = useMemo(() => {
    const seen = new Set();
    return sentences.filter((record) => {
      if (seen.has(record.srNo)) {
        return false;
      }
      seen.add(record.srNo);
      return true;
    });
  }, []);

  const field = language === "Marathi" ? "marathi" : "english";

  // Reset the search box whenever the language changes.
  useEffect(() => {
    setSearchQuery("");
  }, [language]);

  // Focus the search input whenever the dropdown opens.
  useEffect(() => {
    if (isOpen && searchInputRef.current) {
      searchInputRef.current.focus();
    }
  }, [isOpen]);

  // Close the dropdown when clicking outside or pressing Escape.
  useEffect(() => {
    if (!isOpen) {
      return undefined;
    }

    function handleMouseDown(event) {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target)
      ) {
        setIsOpen(false);
      }
    }

    function handleKeyDown(event) {
      if (event.key === "Escape") {
        setIsOpen(false);
        if (triggerRef.current) {
          triggerRef.current.focus();
        }
      }
    }

    document.addEventListener("mousedown", handleMouseDown);
    document.addEventListener("keydown", handleKeyDown);

    return () => {
      document.removeEventListener("mousedown", handleMouseDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [isOpen]);

  const normalizedQuery = normalizeSentence(searchQuery);

  const filteredOptions = useMemo(() => {
    if (!normalizedQuery) {
      return uniqueSentences;
    }

    return uniqueSentences.filter((record) => {
      const sentenceMatch = normalizeSentence(record[field]).includes(
        normalizedQuery
      );
      const numberMatch = String(record.srNo) === normalizedQuery;
      return sentenceMatch || numberMatch;
    });
  }, [uniqueSentences, field, normalizedQuery]);

  const selectedRecord = useMemo(
    () => uniqueSentences.find((record) => record.srNo === selectedSrNo) || null,
    [uniqueSentences, selectedSrNo]
  );

  function handleOptionClick(record) {
    onSelectSentence(record);
    setIsOpen(false);
    setSearchQuery("");
  }

  function handleClearClick() {
    onClearSelection();
    setSearchQuery("");
  }

  const placeholderText =
    language === "Marathi"
      ? `Select a Marathi sentence (${uniqueSentences.length} available)...`
      : `Select an English sentence (${uniqueSentences.length} available)...`;

  const searchPlaceholder =
    language === "Marathi"
      ? "Search Marathi sentences..."
      : "Search English sentences...";

  return (
    <div className={styles.wrapper} ref={containerRef}>
      <div className={styles.labelRow}>
        <label id={labelId} className={styles.label}>
          Sentence
        </label>
        {selectedRecord ? (
          <button
            type="button"
            onClick={handleClearClick}
            className={styles.clearLink}
          >
            Clear selection
          </button>
        ) : null}
      </div>

      <button
        ref={triggerRef}
        type="button"
        className={`${styles.trigger} ${isOpen ? styles.triggerOpen : ""} ${
          error ? styles.triggerError : ""
        }`}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
        aria-labelledby={labelId}
        aria-controls={listboxId}
        aria-invalid={Boolean(error)}
        aria-describedby={error ? errorId : undefined}
        onClick={() => setIsOpen((prev) => !prev)}
      >
        <span
          className={
            selectedRecord ? styles.triggerText : styles.triggerPlaceholder
          }
        >
          {selectedRecord
            ? `#${selectedRecord.srNo} — ${selectedRecord[field]}`
            : placeholderText}
        </span>
        <svg
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
          className={`${styles.chevron} ${isOpen ? styles.chevronOpen : ""}`}
        >
          <path d="m6 9 6 6 6-6" />
        </svg>
      </button>

      {isOpen ? (
        <div className={styles.menu}>
          <div className={styles.searchBox}>
            <input
              ref={searchInputRef}
              type="search"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              placeholder={searchPlaceholder}
              className={styles.searchInput}
              aria-label={searchPlaceholder}
            />
            <span className={styles.count}>
              {filteredOptions.length} / {uniqueSentences.length}
            </span>
          </div>

          <ul
            id={listboxId}
            role="listbox"
            aria-labelledby={labelId}
            className={styles.list}
          >
            {filteredOptions.length === 0 ? (
              <li className={styles.emptyOption}>
                No {language} sentences match your search.
              </li>
            ) : (
              filteredOptions.map((record) => {
                const isSelected = record.srNo === selectedSrNo;
                return (
                  <li
                    key={record.srNo}
                    role="option"
                    aria-selected={isSelected}
                  >
                    <button
                      type="button"
                      className={`${styles.option} ${
                        isSelected ? styles.optionSelected : ""
                      }`}
                      onClick={() => handleOptionClick(record)}
                    >
                      <span className={styles.optionNum}>#{record.srNo}</span>
                      <span className={styles.optionText}>{record[field]}</span>
                    </button>
                  </li>
                );
              })
            )}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
