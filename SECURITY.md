# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 3.x     | ✅ Active support |
| 2.x     | ⚠️ Security fixes only |
| 1.x     | ❌ No longer supported |

---

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for security vulnerabilities.**

If you discover a security issue, please report it privately:

1. **Email:** security@yourdomain.com  
   _(Replace with your actual contact before publishing)_
2. **Subject line:** `[AutoInsight AI] Security Vulnerability Report`
3. **Include:**
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

We will acknowledge your report within **48 hours** and aim to release a fix within **7 days** for critical issues.

---

## Security Considerations

### API Keys
- API keys entered in the sidebar are **never stored** between sessions
- Keys configured via `.streamlit/secrets.toml` are **never committed** to version control (see `.gitignore`)
- Never hardcode API keys in source code

### Uploaded Data
- Uploaded CSV files are processed **in-memory only** within the Streamlit session
- No data is written to disk beyond the session
- No data is sent to any third party **except** the Gemini API (only when AI insights are explicitly requested)

### Gemini API Data Usage
- When AI insights are generated, dataset metadata (shape, column names, summary statistics) and model results are sent to the Gemini API
- **Raw row-level data is never sent** to Gemini
- Review [Google's data usage policy](https://ai.google.dev/terms) before processing sensitive datasets

### Dependencies
- We use pinned dependency ranges in `requirements.txt`
- Run `pip audit` periodically to check for known vulnerabilities:
  ```bash
  pip install pip-audit
  pip-audit
  ```

---

## Responsible Disclosure

We follow the principle of **coordinated disclosure**. We ask that you:

1. Give us reasonable time to investigate and fix the issue before public disclosure
2. Not exploit the vulnerability or access/modify others' data
3. Act in good faith

We will credit security researchers in our changelog (with permission).
