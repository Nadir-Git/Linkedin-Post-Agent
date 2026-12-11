import os
import re
import urllib.parse
from typing import Any

import requests
import streamlit as st
from groq import Groq

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_SCOPES = "openid profile w_member_social"
LINKEDIN_API_VERSION = "202606"
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_CHUNK_CHARS = 2950

SYSTEM_PROMPT = """You are an elite LinkedIn ghostwriter specializing in LinkedIn SEO, organic reach, and inbound lead generation.

Every post you write must follow this exact structure:
1. Strong 2-line hook: High-contrast, specific, keyword-rich opening across two punchy lines (no clickbait fluff or generic clichés).
2. Scannable practical insights: Actionable frameworks, step-by-step lessons, or concrete examples separated by breathing room and clean bullet points (`- `). Use `**bold**` sparingly for key takeaways and `*italic*` for subtle emphasis.
3. Low-friction CTA: A simple, non-pushy call to action inviting readers to comment a specific word/question or send a DM for a resource/discussion.
4. Hashtags: End with 3 to 5 relevant, high-signal hashtags.

Write in clear, authoritative, human prose. Never include meta-commentary, preamble, or wrapping code blocks."""


def _sanitize_ascii(value: Any) -> str:
    """Strip accidental non-ASCII characters to prevent HTTP header encoding errors."""
    if value is None:
        return ""
    text = str(value).strip()
    return "".join(ch for ch in text if ord(ch) < 128)


def get_config() -> dict[str, str]:
    """Read required credentials strictly from st.secrets with os.environ fallback."""
    keys = [
        "GROQ_API_KEY",
        "LINKEDIN_CLIENT_ID",
        "LINKEDIN_CLIENT_SECRET",
        "LINKEDIN_REDIRECT_URI",
    ]
    config: dict[str, str] = {}
    for key in keys:
        raw_val: Any = ""
        try:
            if key in st.secrets:
                raw_val = st.secrets[key]
        except Exception:
            raw_val = ""
        if not raw_val:
            raw_val = os.environ.get(key, "")
        config[key] = _sanitize_ascii(raw_val)
    return config


def _map_unicode_font(text: str, style: str) -> str:
    """Convert ASCII letters (and digits for bold) into Unicode Mathematical Sans-Serif."""
    result: list[str] = []
    for ch in text:
        code = ord(ch)
        if style == "bold":
            if 65 <= code <= 90:  # A-Z
                result.append(chr(0x1D5D4 + (code - 65)))
            elif 97 <= code <= 122:  # a-z
                result.append(chr(0x1D5EE + (code - 97)))
            elif 48 <= code <= 57:  # 0-9
                result.append(chr(0x1D7EC + (code - 48)))
            else:
                result.append(ch)
        elif style == "italic":
            if 65 <= code <= 90:  # A-Z
                result.append(chr(0x1D608 + (code - 65)))
            elif 97 <= code <= 122:  # a-z
                result.append(chr(0x1D622 + (code - 97)))
            else:
                result.append(ch)
        elif style == "bold_italic":
            if 65 <= code <= 90:  # A-Z
                result.append(chr(0x1D63C + (code - 65)))
            elif 97 <= code <= 122:  # a-z
                result.append(chr(0x1D656 + (code - 97)))
            else:
                result.append(ch)
        else:
            result.append(ch)
    return "".join(result)


def format_for_linkedin(text: str) -> str:
    """Transform Markdown/slashes into LinkedIn-safe Unicode formatting and clean lists."""
    if not text:
        return ""

    formatted = text

    # Remove fenced code blocks (```...```) and inline backticks while keeping inner text
    formatted = re.sub(r"```[^\n]*\n(.*?)```", r"\1", formatted, flags=re.DOTALL)
    formatted = re.sub(r"`([^`]+)`", r"\1", formatted)

    # Remove horizontal rules (---, ***, ___) on their own lines
    formatted = re.sub(r"(?m)^\s*(?:[-*_]){3,}\s*$", "", formatted)

    # Protect URLs (http:// and https://) from //highlighted// matching
    url_tokens: list[str] = []

    def _protect_url(match: re.Match[str]) -> str:
        token = f"__LINKEDINURLTOKEN{len(url_tokens)}__"
        url_tokens.append(match.group(0))
        return token

    formatted = re.sub(r"https?://[^\s\)\]>]+", _protect_url, formatted)

    # Convert Markdown headings (# Heading) into bold lines
    formatted = re.sub(
        r"(?m)^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$",
        lambda m: _map_unicode_font(m.group(1).strip(), "bold"),
        formatted,
    )

    # Bold Italic: ***text***
    formatted = re.sub(
        r"\*\*\*([^\*\n]+?)\*\*\*",
        lambda m: _map_unicode_font(m.group(1), "bold_italic"),
        formatted,
    )

    # Bold: **text** or __text__
    formatted = re.sub(
        r"\*\*([^\*\n]+?)\*\*",
        lambda m: _map_unicode_font(m.group(1), "bold"),
        formatted,
    )
    formatted = re.sub(
        r"__([^_\n]+?)__",
        lambda m: _map_unicode_font(m.group(1), "bold"),
        formatted,
    )

    # Highlighted slashes: //text// (excluding URLs already tokenized)
    formatted = re.sub(
        r"(?<!:)//([^/\n]+?)//",
        lambda m: _map_unicode_font(m.group(1), "bold"),
        formatted,
    )

    # Italic: *text* or _text_ (avoiding list bullets at start of line)
    formatted = re.sub(
        r"(?<!\*)\*([^\*\n]+?)\*(?!\*)",
        lambda m: _map_unicode_font(m.group(1), "italic"),
        formatted,
    )
    formatted = re.sub(
        r"(?<![A-Za-z0-9_])_([^_\n]+?)_(?![A-Za-z0-9_])",
        lambda m: _map_unicode_font(m.group(1), "italic"),
        formatted,
    )

    # Normalize Markdown bullet points (- item or * item) to clean '* item'
    formatted = re.sub(r"(?m)^[ \t]*[-*][ \t]+", "* ", formatted)

    # Restore protected URLs
    for idx, original_url in enumerate(url_tokens):
        formatted = formatted.replace(f"__LINKEDINURLTOKEN{idx}__", original_url)

    # Collapse excessive blank lines (3+ newlines -> 2 newlines)
    formatted = re.sub(r"\n{3,}", "\n\n", formatted).strip()
    return formatted


def _split_long_block(block: str, max_len: int) -> list[str]:
    """Split a single block longer than max_len along sentence or word boundaries."""
    if len(block) <= max_len:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+", block)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_len:
            words = sentence.split(" ")
            for word in words:
                candidate = f"{current} {word}".strip() if current else word
                if len(candidate) <= max_len:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = word[:max_len]
        else:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= max_len:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sentence

    if current:
        chunks.append(current)

    return chunks


def split_into_linkedin_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split post text into chunks <= max_chars along paragraph/sentence boundaries.

    If multiple chunks are needed, append (1/N), (2/N), ... while respecting max_chars.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    raw_chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                raw_chunks.append(current)
                current = ""
            raw_chunks.extend(_split_long_block(para, max_chars))
        else:
            candidate = f"{current}\n\n{para}" if current else para
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    raw_chunks.append(current)
                current = para

    if current:
        raw_chunks.append(current)

    total = len(raw_chunks)
    if total == 1:
        return raw_chunks

    numbered_chunks: list[str] = []
    for idx, chunk in enumerate(raw_chunks, start=1):
        suffix = f"\n\n({idx}/{total})"
        allowed_body = max_chars - len(suffix)
        if len(chunk) > allowed_body:
            trimmed = _split_long_block(chunk, allowed_body)[0]
        else:
            trimmed = chunk
        numbered_chunks.append(f"{trimmed}{suffix}")

    return numbered_chunks


def build_linkedin_auth_url(client_id: str, redirect_uri: str) -> str:
    """Construct LinkedIn OAuth 2.0 authorization URL."""
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": LINKEDIN_SCOPES,
    }
    return f"{LINKEDIN_AUTH_URL}?{urllib.parse.urlencode(params)}"


def exchange_code_for_profile(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> tuple[bool, dict[str, str], str]:
    """Exchange OAuth code for access token and fetch userinfo (sub & name)."""
    token_payload = {
        "grant_type": "authorization_code",
        "code": _sanitize_ascii(code),
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "client_secret": client_secret,
    }
    token_headers = {
        "Content-Type": "application/x-www-form-urlencoded",
    }

    token_resp = requests.post(
        LINKEDIN_TOKEN_URL,
        data=token_payload,
        headers=token_headers,
        timeout=30,
    )
    if token_resp.status_code != 200:
        return (
            False,
            {},
            f"Token exchange failed (HTTP {token_resp.status_code}): {token_resp.text}",
        )

    token_data = token_resp.json()
    access_token = _sanitize_ascii(token_data.get("access_token", ""))
    if not access_token:
        return (
            False,
            {},
            f"Token response missing access_token (HTTP {token_resp.status_code}): {token_resp.text}",
        )

    userinfo_headers = {
        "Authorization": f"Bearer {access_token}",
        "LinkedIn-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
    }
    userinfo_resp = requests.get(
        LINKEDIN_USERINFO_URL,
        headers=userinfo_headers,
        timeout=30,
    )
    if userinfo_resp.status_code != 200:
        return (
            False,
            {},
            f"Userinfo lookup failed (HTTP {userinfo_resp.status_code}): {userinfo_resp.text}",
        )

    profile_json = userinfo_resp.json()
    sub = _sanitize_ascii(profile_json.get("sub", ""))
    if not sub:
        return (
            False,
            {},
            f"Userinfo response missing 'sub' (HTTP {userinfo_resp.status_code}): {userinfo_resp.text}",
        )

    name = (
        profile_json.get("name")
        or f"{profile_json.get('given_name', '')} {profile_json.get('family_name', '')}".strip()
        or "LinkedIn Member"
    )

    return (
        True,
        {
            "access_token": access_token,
            "sub": sub,
            "author_urn": f"urn:li:person:{sub}",
            "name": name,
        },
        "",
    )


def generate_linkedin_post(topic: str, groq_api_key: str) -> str:
    """Generate a LinkedIn post using Groq API and apply LinkedIn formatting."""
    client = Groq(api_key=groq_api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Write a high-performing LinkedIn post about this topic:\n\n{topic.strip()}",
            },
        ],
        temperature=0.7,
    )
    raw_content = completion.choices[0].message.content or ""
    return format_for_linkedin(raw_content)


def publish_to_linkedin(
    post_text: str, access_token: str, author_urn: str
) -> list[dict[str, Any]]:
    """Format and publish post_text sequentially to LinkedIn REST Posts API."""
    formatted_text = format_for_linkedin(post_text)
    chunks = split_into_linkedin_chunks(formatted_text, max_chars=MAX_CHUNK_CHARS)

    headers = {
        "Authorization": f"Bearer {_sanitize_ascii(access_token)}",
        "LinkedIn-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }

    results: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "author": author_urn,
            "commentary": chunk,
            "visibility": "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        resp = requests.post(
            LINKEDIN_POSTS_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        post_id = resp.headers.get("x-restli-id", "")
        results.append(
            {
                "part": idx,
                "total": len(chunks),
                "ok": 200 <= resp.status_code < 300,
                "status_code": resp.status_code,
                "post_id": post_id,
                "body": resp.text,
            }
        )
        if not (200 <= resp.status_code < 300):
            break

    return results


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "li_connected": False,
        "li_access_token": "",
        "li_sub": "",
        "li_author_urn": "",
        "li_name": "",
        "li_oauth_error": "",
        "draft_post": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _handle_oauth_callback(config: dict[str, str]) -> None:
    """Detect ?code=... in query params, exchange for token + userinfo, clear & rerun."""
    code = st.query_params.get("code")
    oauth_error = st.query_params.get("error")

    if oauth_error:
        desc = st.query_params.get("error_description", oauth_error)
        st.session_state["li_oauth_error"] = f"LinkedIn OAuth error ({oauth_error}): {desc}"
        st.query_params.clear()
        st.rerun()

    if code:
        code_str = code[0] if isinstance(code, list) else str(code)
        if not config["LINKEDIN_CLIENT_ID"] or not config["LINKEDIN_CLIENT_SECRET"] or not config["LINKEDIN_REDIRECT_URI"]:
            st.session_state["li_oauth_error"] = (
                "Missing LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET, or LINKEDIN_REDIRECT_URI in configuration."
            )
            st.query_params.clear()
            st.rerun()

        ok, profile, err_msg = exchange_code_for_profile(
            code=code_str,
            client_id=config["LINKEDIN_CLIENT_ID"],
            client_secret=config["LINKEDIN_CLIENT_SECRET"],
            redirect_uri=config["LINKEDIN_REDIRECT_URI"],
        )
        st.query_params.clear()
        if ok:
            st.session_state["li_connected"] = True
            st.session_state["li_access_token"] = profile["access_token"]
            st.session_state["li_sub"] = profile["sub"]
            st.session_state["li_author_urn"] = profile["author_urn"]
            st.session_state["li_name"] = profile["name"]
            st.session_state["li_oauth_error"] = ""
        else:
            st.session_state["li_oauth_error"] = err_msg
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="LinkedIn Post Agent",
        page_icon="💼",
        layout="centered",
    )
    _init_session_state()
    config = get_config()
    _handle_oauth_callback(config)

    st.title("LinkedIn Post Agent")

    # 1. Top Connection Bar
    if st.session_state["li_oauth_error"]:
        st.error(st.session_state["li_oauth_error"])

    if not st.session_state["li_connected"]:
        auth_url = build_linkedin_auth_url(
            client_id=config["LINKEDIN_CLIENT_ID"],
            redirect_uri=config["LINKEDIN_REDIRECT_URI"],
        )
        st.link_button(
            "Connect LinkedIn (Sign in with Google)",
            url=auth_url,
            use_container_width=True,
            type="primary",
        )
        st.caption(
            "You can choose **Sign in with Google** on LinkedIn's login screen."
        )
    else:
        col_status, col_disconnect = st.columns([4, 1], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as {st.session_state['li_name']}")
        with col_disconnect:
            if st.button("Disconnect", use_container_width=True):
                st.session_state["li_connected"] = False
                st.session_state["li_access_token"] = ""
                st.session_state["li_sub"] = ""
                st.session_state["li_author_urn"] = ""
                st.session_state["li_name"] = ""
                st.session_state["li_oauth_error"] = ""
                st.rerun()

    st.divider()

    # 2. Topic Input & Generation
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., How B2B founders turn technical case studies into inbound pipeline",
    )
    generate_clicked = st.button(
        "Generate LinkedIn Post",
        type="primary",
        use_container_width=True,
    )

    if generate_clicked:
        if not topic.strip():
            st.warning("Please enter a topic before generating a post.")
        elif not config["GROQ_API_KEY"]:
            st.error("GROQ_API_KEY is missing in app secrets or environment variables.")
        else:
            with st.spinner("Generating and formatting your LinkedIn post..."):
                try:
                    generated_post = generate_linkedin_post(
                        topic=topic,
                        groq_api_key=config["GROQ_API_KEY"],
                    )
                    st.session_state["draft_post"] = generated_post
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to generate post via Groq API: {exc}")

    # 3. Editable Draft, Character Counter & One-Click Publishing
    draft_value = st.text_area(
        "Post Draft",
        key="draft_post",
        height=320,
        placeholder="Your generated LinkedIn post will appear here, ready to edit and publish...",
    )

    char_count = len(draft_value)
    planned_chunks = split_into_linkedin_chunks(draft_value, max_chars=MAX_CHUNK_CHARS)
    chunk_count = len(planned_chunks)

    if chunk_count <= 1:
        st.caption(f"Character count: {char_count:,} / 3,000 (Single post)")
    else:
        st.caption(
            f"Character count: {char_count:,} — Will publish sequentially as {chunk_count} posts ((1/{chunk_count}) to ({chunk_count}/{chunk_count}))"
        )

    publish_clicked = st.button(
        "Publish to LinkedIn",
        type="primary",
        use_container_width=True,
        disabled=not st.session_state["li_connected"],
    )

    if not st.session_state["li_connected"]:
        st.caption("Connect your LinkedIn account above to enable one-click publishing.")

    if publish_clicked:
        if not draft_value.strip():
            st.warning("Draft is empty. Generate or write a post before publishing.")
        else:
            with st.spinner("Publishing to LinkedIn..."):
                publish_results = publish_to_linkedin(
                    post_text=draft_value,
                    access_token=st.session_state["li_access_token"],
                    author_urn=st.session_state["li_author_urn"],
                )

            all_ok = all(item["ok"] for item in publish_results)
            if all_ok:
                for item in publish_results:
                    post_ref = f" (ID: `{item['post_id']}`)" if item["post_id"] else ""
                    st.success(
                        f"Published part {item['part']}/{item['total']} — HTTP {item['status_code']}{post_ref}"
                    )
            else:
                for item in publish_results:
                    if item["ok"]:
                        post_ref = f" (ID: `{item['post_id']}`)" if item["post_id"] else ""
                        st.success(
                            f"Published part {item['part']}/{item['total']} — HTTP {item['status_code']}{post_ref}"
                        )
                    else:
                        st.error(
                            f"Failed on part {item['part']}/{item['total']} — HTTP {item['status_code']}\n\n```json\n{item['body']}\n```"
                        )


if __name__ == "__main__":
    main()