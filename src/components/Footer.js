import SignBridgeLogo from "./SignBridgeLogo";
import styles from "./Footer.module.css";

export default function Footer() {
  const currentYear = new Date().getFullYear();

  return (
    <footer className={styles.footer}>
      <div className={styles.inner}>
        <SignBridgeLogo size="sm" />
        <p className={styles.text}>
          &copy; {currentYear} Bridging communication through Indian Sign
          Language.
        </p>
      </div>
    </footer>
  );
}
