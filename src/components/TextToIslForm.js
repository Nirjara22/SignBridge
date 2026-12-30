"use client";

import { useRef, useState } from "react";
import sentences from "@/data/isl-sentences.json";
import ExploreSentences from "./ExploreSentences";
import SentenceDropdown from "./SentenceDropdown";
import styles from "./TextToIslForm.module.css";

export default function TextToIslForm() {
  const [language, setLanguage] = useState("English");
  const [selectedSrNo, setSelectedSrNo] = useState(null);
  const [error, setError] = useState("");
  const [hasSearched, setHasSearched] = useState(false);
  const [matchedRecord, setMatchedRecord] = useState(null);
  const [selectedVideoIndex, setSelectedVideoIndex] = useState(0);
  const [selectedPrompt, setSelectedPrompt] = useState(false);

  const formSectionRef = useRef(null);
  const findSignButtonRef = useRef(null);

  function handleLanguageChange(event) {
    const nextLanguage = event.target.value;
    setLanguage(nextLanguage);
    setHasSearched(false);
    setMatchedRecord(null);
    setSelectedVideoIndex(0);
    setError("");
    setSelectedPrompt(selectedSrNo !== null);
  }

  function handleDropdownSelect(record) {
    setSelectedSrNo(record.srNo);
    setError("");
    setHasSearched(false);
    setMatchedRecord(null);
    setSelectedVideoIndex(0);
    setSelectedPrompt(true);
  }

  function handleClearDropdown() {
    setSelectedSrNo(null);
    setError("");
    setHasSearched(false);
    setMatchedRecord(null);
    setSelectedVideoIndex(0);
    setSelectedPrompt(false);
  }

  function handleSelectSentence(record, targetLanguage) {
    setLanguage(targetLanguage);
    setSelectedSrNo(record.srNo);
    setError("");
    setHasSearched(false);
    setMatchedRecord(null);
    setSelectedVideoIndex(0);
    setSelectedPrompt(true);

    if (formSectionRef.current) {
      formSectionRef.current.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    }

    if (findSignButtonRef.current) {
      findSignButtonRef.current.focus({ preventScroll: true });
    }
  }

  function handleSubmit(event) {
    event.preventDefault();

    if (selectedSrNo === null) {
      setError("Please select a sentence from the dropdown before clicking Find Sign.");
      setHasSearched(false);
      setMatchedRecord(null);
      setSelectedVideoIndex(0);
      setSelectedPrompt(false);
      return;
    }

    const match =
      sentences.find((record) => record.srNo === selectedSrNo) || null;

    setError("");
    setHasSearched(true);
    setMatchedRecord(match);
    setSelectedVideoIndex(0);
    setSelectedPrompt(false);
  }

  const activeVideoFilename = matchedRecord
    ? matchedRecord.videos[selectedVideoIndex] || matchedRecord.videos[0]
    : null;

  const activeVideoUrl = activeVideoFilename
    ? `/api/videos/${encodeURIComponent(activeVideoFilename)}`
    : null;

  const statusBadgeText = !hasSearched
    ? "Ready"
    : matchedRecord
      ? `Match found • #${matchedRecord.srNo}`
      : "No match";

  return (
    <>
      <div className={styles.layout} ref={formSectionRef}>
        {/* Input Form Panel */}
        <section className={styles.panel} aria-labelledby="input-heading">
          <h2 id="input-heading" className={styles.panelTitle}>
            Choose a Sentence
          </h2>

          <form onSubmit={handleSubmit} className={styles.form} noValidate>
            <div className={styles.field}>
              <label htmlFor="language-select" className={styles.label}>
                Language
              </label>
              <select
                id="language-select"
                value={language}
                onChange={handleLanguageChange}
                className={styles.select}
              >
                <option value="English">English</option>
                <option value="Marathi">Marathi</option>
              </select>
            </div>

            <div className={styles.field}>
              <SentenceDropdown
                language={language}
                selectedSrNo={selectedSrNo}
                onSelectSentence={handleDropdownSelect}
                onClearSelection={handleClearDropdown}
                error={error}
                errorId="sentence-error"
              />
              {selectedPrompt ? (
                <p className={styles.filledHint}>
                  Selected in <strong>{language}</strong>. Click{" "}
                  <strong>Find Sign</strong> to display the matching video.
                </p>
              ) : null}
              {error ? (
                <p id="sentence-error" role="alert" className={styles.errorText}>
                  {error}
                </p>
              ) : null}
            </div>

            <div className={styles.actions}>
              <button
                ref={findSignButtonRef}
                type="submit"
                className={styles.button}
              >
                Find Sign
              </button>
            </div>
          </form>
        </section>

        {/* Result Display Panel */}
        <section
          className={styles.panel}
          aria-labelledby="result-heading"
          aria-live="polite"
        >
          <div className={styles.resultHeader}>
            <h2 id="result-heading" className={styles.panelTitle}>
              Translation Result
            </h2>
            <span
              className={`${styles.statusBadge} ${
                matchedRecord ? styles.statusSuccess : ""
              }`}
            >
              {statusBadgeText}
            </span>
          </div>

          {/* Before any search */}
          {!hasSearched ? (
            <>
              <div className={styles.noticeBox}>
                <p className={styles.noticeText}>
                  Select a sentence in English or Marathi from the dropdown and
                  click Find Sign to view the matching ISL video.
                </p>
              </div>

              <div className={styles.videoPlaceholder}>
                <svg
                  width="36"
                  height="36"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                  className={styles.videoIcon}
                >
                  <rect x="3" y="5" width="18" height="14" rx="2.5" />
                  <path d="m10 9.5 5 2.5-5 2.5z" />
                </svg>
                <p className={styles.videoLabel}>
                  The matching ISL video will play here.
                </p>
              </div>
            </>
          ) : null}

          {/* Match not found (defensive fallback) */}
          {hasSearched && !matchedRecord ? (
            <div className={styles.noMatchBox} role="status">
              <p className={styles.noMatchText}>
                No matching sentence found in our current dataset. Try another
                sentence.
              </p>
            </div>
          ) : null}

          {/* Match found */}
          {matchedRecord ? (
            <>
              <div className={styles.videoWrapper}>
                <video
                  key={activeVideoUrl}
                  controls
                  preload="metadata"
                  playsInline
                  className={styles.videoPlayer}
                >
                  <source src={activeVideoUrl} type="video/mp4" />
                  Your browser does not support HTML5 video playback.
                </video>
              </div>

              {matchedRecord.videos.length > 1 ? (
                <div
                  className={styles.recordingSwitcher}
                  role="group"
                  aria-label="Choose video recording"
                >
                  <span className={styles.switcherLabel}>Recordings:</span>
                  <div className={styles.switcherButtons}>
                    {matchedRecord.videos.map((filename, index) => {
                      const isActive = index === selectedVideoIndex;
                      return (
                        <button
                          key={filename}
                          type="button"
                          onClick={() => setSelectedVideoIndex(index)}
                          className={`${styles.switcherButton} ${
                            isActive ? styles.switcherActive : ""
                          }`}
                          aria-pressed={isActive}
                        >
                          Recording {index + 1}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : null}

              <dl className={styles.detailsGrid}>
                <div className={styles.detailItem}>
                  <dt className={styles.detailLabel}>English Sentence</dt>
                  <dd className={styles.detailValue}>
                    {matchedRecord.english}
                  </dd>
                </div>
                <div className={styles.detailItem}>
                  <dt className={styles.detailLabel}>Marathi Sentence</dt>
                  <dd className={styles.detailValue}>
                    {matchedRecord.marathi}
                  </dd>
                </div>
                <div className={`${styles.detailItem} ${styles.detailFull}`}>
                  <dt className={styles.detailLabel}>ISL Gloss</dt>
                  <dd className={styles.detailValue}>
                    {matchedRecord.islGloss}
                  </dd>
                </div>
              </dl>

              <p className={styles.videoFilename}>
                Playing file: <code>{activeVideoFilename}</code>
              </p>
            </>
          ) : null}
        </section>
      </div>

      <ExploreSentences onSelectSentence={handleSelectSentence} />
    </>
  );
}
