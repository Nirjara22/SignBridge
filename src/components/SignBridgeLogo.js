import styles from "./SignBridgeLogo.module.css";

/**
 * Official SignBridge brand lockup:
 * [Uploaded logo image] SignBridge
 * Preserves the exact uploaded PNG (/signbridge-logo.png, 312x263) without
 * stretching, cropping, or modifying its artwork.
 */
export default function SignBridgeLogo({ size = "md" }) {
  return (
    <span className={`${styles.logo} ${styles[size]}`}>
      <img
        src="/signbridge-logo.png"
        alt="SignBridge Logo"
        width={312}
        height={263}
        className={styles.image}
      />
      <span className={styles.brandText}>SignBridge</span>
    </span>
  );
}
