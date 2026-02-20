import os
import re
import time
import argparse
from typing import Dict, List, Optional, Tuple, Any

import requests
import pandas as pd
from dotenv import load_dotenv

TOKEN_URL = "https://accounts.spotify.com/api/token"
API_BASE = "https://api.spotify.com/v1"
PANDAS_READ_KW = dict(engine="python")


# ---------------------------
# Utils (pulizia stringhe & parsing ID)
# ---------------------------

def clean_str(x: Optional[str]) -> str:
    if x is None:
        return ""
    s = str(x).replace("\ufeff", "").strip()
    return "" if s.lower() == "nan" else s


def extract_track_id(x: str) -> str:
    """
    Accetta URL/URI/ID e restituisce l'ID (22 char alfanumerico) se presente,
    altrimenti ritorna la stringa così com'è (fallback).
    """
    s = clean_str(x)
    if not s:
        return ""
    m = re.search(r"open\.spotify\.com/track/([A-Za-z0-9]+)", s)
    if m:
        return m.group(1)
    m = re.search(r"spotify:track:([A-Za-z0-9]+)", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9]{22}", s):
        return s
    return s  # fallback


# ---------------------------
# Auth
# ---------------------------

def get_access_token(client_id: str, client_secret: str) -> str:
    r = requests.post(
        TOKEN_URL,
        data={"grant_type": "client_credentials"},
        auth=(client_id, client_secret),
        timeout=20
    )
    r.raise_for_status()
    return r.json()["access_token"]


# ---------------------------
# GET robusto con gestione Rate Limit (429) e debug
# ---------------------------

def sget(
    url: str,
    token: str,
    params: Optional[Dict[str, Any]] = None,
    debug: bool = False,
    max_retries: int = 3
) -> Dict:
    h = {"Authorization": f"Bearer {token}"}
    last = None
    for attempt in range(max_retries + 1):
        r = requests.get(url, headers=h, params=params, timeout=25)
        if r.status_code == 429:
            retry_after = int(r.headers.get("Retry-After", "2"))
            if debug:
                print(
                    f"[429] Rate limited. Retry-After={retry_after}s "
                    f"(attempt {attempt+1}/{max_retries+1})"
                )
            time.sleep(retry_after + 1)
            continue
        last = r
        if debug:
            print(f"[HTTP] GET {url} params={params} status={r.status_code}")
            if r.status_code >= 400:
                try:
                    print("[HTTP][body]", r.json())
                except Exception:
                    print("[HTTP][body-text]", r.text[:500])
        r.raise_for_status()
        return r.json()
    if last is None:
        raise RuntimeError("Errore HTTP imprevisto senza risposta")
    last.raise_for_status()
    return last.json()


# ---------------------------
# Search ID da track/artist (con fallback)
# ---------------------------

def search_track_id_with_fallback(
    query: str,
    token: str,
    market: Optional[str] = None,
    debug: bool = False
) -> Optional[str]:
    """
    Prova:
      1) query così com'è
      2) senza virgolette
      3) solo titolo se query era del tipo track:"..." artist:"..."
    """
    if not query or not str(query).strip():
        return None

    def _do_search(q: str) -> Optional[str]:
        params = {"q": q, "type": "track", "limit": 1}
        if market:
            params["market"] = market
        data = sget(f"{API_BASE}/search", token, params=params, debug=debug)
        items = data.get("tracks", {}).get("items", []) or []
        return items[0].get("id") if items else None

    # Tentativo 1
    if debug:
        print(f"[search] q={query}")
    found = _do_search(query)
    if found:
        return found

    # Tentativo 2: senza virgolette
    q2 = query.replace('"', "")
    if q2 != query:
        if debug:
            print(f"[fallback] Nessun risultato. Riprovo senza virgolette: {q2}")
        found = _do_search(q2)
        if found:
            return found

    # Tentativo 3: solo titolo se presente track:"..."
    m = re.search(r'track:"([^"]+)"', query)
    title_only = m.group(1) if m else None
    if title_only:
        if debug:
            print(f"[fallback] Provo solo con titolo: {title_only}")
        found = _do_search(title_only)
        if found:
            return found

    return None


# ---------------------------
# Get Track (singolo o batch)
# ---------------------------

def get_track_by_id(
    tid: str,
    token: str,
    market: Optional[str],
    debug: bool = False
) -> Optional[Dict]:
    params = {"market": market} if market else None
    try:
        return sget(f"{API_BASE}/tracks/{tid}", token, params=params, debug=debug)
    except requests.HTTPError as e:
        if debug:
            print(f"[tracks/{{id}}][error] {tid} -> {e}")
        return None


def get_tracks_batch(
    ids: List[str],
    token: str,
    market: Optional[str],
    debug: bool = False
) -> List[Optional[Dict]]:
    """Usa /v1/tracks?ids=...; mantiene l’ordine."""
    out: List[Optional[Dict]] = []
    for i in range(0, len(ids), 50):
        chunk = [x for x in ids[i:i+50] if x]
        if not chunk:
            out.extend([None] * (len(ids[i:i+50])))
            continue
        params = {"ids": ",".join(chunk)}
        if market:
            params["market"] = market
        try:
            data = sget(f"{API_BASE}/tracks", token, params=params, debug=debug)
            items = data.get("tracks", []) or []
            out.extend(items)
        except requests.HTTPError as e:
            if debug:
                print("[/tracks batch][error]", e)
            # fallback per id singolo
            for tid in chunk:
                out.append(get_track_by_id(tid, token, market, debug=debug))
    return out


# ---------------------------
# Flatten Track -> colonne stabili per CSV
# ---------------------------

def flatten_track(obj: Optional[Dict]) -> Dict[str, Any]:
    if not obj:
        return {
            "id": None, "name": None, "duration_ms": None, "explicit": None,
            "popularity": None, "preview_url": None, "is_local": None,
            "album_id": None, "album_name": None, "album_release_date": None,
            "album_type": None, "album_total_tracks": None,
            "album_uri": None, "album_href": None,
            "artists_names": None, "artists_ids": None,
            "available_markets_count": None, "is_playable": None,
            "restriction_reason": None, "external_isrc": None,
            "external_spotify_url": None, "href": None, "uri": None, "type": None
        }

    album = obj.get("album") or {}
    artists = obj.get("artists") or []
    ext_ids = obj.get("external_ids") or {}
    ext_urls = obj.get("external_urls") or {}
    restr = obj.get("restrictions") or {}

    return {
        "id": obj.get("id"),
        "name": obj.get("name"),
        "duration_ms": obj.get("duration_ms"),
        "explicit": obj.get("explicit"),
        "popularity": obj.get("popularity"),
        "preview_url": obj.get("preview_url"),
        "is_local": obj.get("is_local"),
        "is_playable": obj.get("is_playable"),
        "restriction_reason": restr.get("reason"),

        "href": obj.get("href"),
        "uri": obj.get("uri"),
        "type": obj.get("type"),
        "external_spotify_url": ext_urls.get("spotify"),

        "album_id": album.get("id"),
        "album_name": album.get("name"),
        "album_release_date": album.get("release_date"),
        "album_type": album.get("album_type"),
        "album_total_tracks": album.get("total_tracks"),
        "album_uri": album.get("uri"),
        "album_href": album.get("href"),

        "artists_names": ", ".join([a.get("name", "") for a in artists if a]),
        "artists_ids": ", ".join([a.get("id", "") for a in artists if a]),

        "available_markets_count": len(obj.get("available_markets") or []),

        "external_isrc": ext_ids.get("isrc"),
    }


# ---------------------------
# Input handling
# ---------------------------

def load_input_csv(
    path: str,
    debug: bool = False,
    limit: Optional[int] = None
) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep=None, **PANDAS_READ_KW)
    except Exception:
        df = pd.read_csv(path)

    df.columns = [c.lower().strip().replace("\ufeff", "") for c in df.columns]

    # Rinomina euristica per compatibilità
    colmap = {}
    for c in df.columns:
        if c in {"id", "spotify_id", "uri", "url"}:
            colmap[c] = "id"
        elif c in {"track", "title", "song", "track_name", "titolo", "brano"}:
            colmap[c] = "track"
        elif c in {"artist", "artists", "artist_name", "artista", "autore"}:
            colmap[c] = "artist"
    if colmap:
        df = df.rename(columns=colmap)

    for c in ("id", "track", "artist"):
        if c in df.columns:
            df[c] = df[c].map(clean_str)

    if "id" in df.columns:
        df["id"] = df["id"].map(extract_track_id)

    if isinstance(limit, int) and limit > 0:
        df = df.head(limit).copy()

    if debug:
        print("[debug] Colonne:", list(df.columns))
        print("[debug] Head:")
        print(df.head(10).to_string(index=False))
    return df


# ---------------------------
# Pipeline: risoluzione ID automatica (con debug columns)
# ---------------------------

def resolve_ids_for_csv(
    df: pd.DataFrame,
    token: str,
    market: Optional[str],
    debug: bool = False
) -> Tuple[pd.DataFrame, List[str]]:
    ids: List[str] = []
    out_rows = []

    for i, row in df.iterrows():
        rd = row.to_dict()
        dbg_query: Optional[str] = None
        dbg_reason: Optional[str] = None

        rid = clean_str(row.get("id", ""))
        title = clean_str(row.get("track", ""))
        artist = clean_str(row.get("artist", ""))

        # Se ho già l'ID, uso quello
        if rid:
            rd["resolved_id"] = rid
            rd["resolved_by_search"] = False
            rd["debug_query"] = None
            rd["debug_reason"] = None
            out_rows.append(rd)
            ids.append(rid)
            if debug:
                print(f"[row {i}] Uso ID esistente: {rid}")
            continue

        # Se non ho id, ma ho metadati
        if title or artist:
            if title and artist:
                q = f'track:"{title}" artist:"{artist}"'
            else:
                q = title or artist
            dbg_query = q
            if debug:
                print(f"[row {i}] search q={q}")
            found_id = search_track_id_with_fallback(q, token, market, debug=debug)
            rid = found_id or ""
            rd["resolved_by_search"] = bool(rid)
            if not rid:
                rd["skip_reason"] = "not_found"
                dbg_reason = "search_returned_zero_results"
        else:
            # Non ho né ID né metadati
            rd["resolved_by_search"] = False
            rd["skip_reason"] = "missing_id_and_metadata"
            dbg_reason = "empty_title_and_artist_after_clean"

        rd["resolved_id"] = rid or None
        rd["debug_query"] = dbg_query
        rd["debug_reason"] = dbg_reason

        if rid:
            ids.append(rid)
        out_rows.append(rd)

    resolved_df = pd.DataFrame(out_rows)

    # salvo eventuali non risolti
    unresolved = resolved_df[resolved_df["resolved_id"].isna()]
    if len(unresolved) > 0:
        unresolved.to_csv("unresolved_rows.csv", index=False, encoding="utf-8")
        print(f"ℹ️  Righe non risolte: {len(unresolved)} → unresolved_rows.csv")

    return resolved_df, ids


# ---------------------------
# Run (singolo e CSV)
# ---------------------------

def run_single(
    id_or_url: str,
    token: str,
    market: Optional[str],
    debug: bool = False
) -> Dict[str, Any]:
    tid = extract_track_id(id_or_url)
    data = get_track_by_id(tid, token, market, debug=debug)
    return flatten_track(data)


def run_csv(
    input_csv: str,
    out_csv: str,
    token: str,
    market: Optional[str],
    debug: bool = False,
    limit: Optional[int] = None
):
    df_in = load_input_csv(input_csv, debug=debug, limit=limit)
    resolved_df, ids = resolve_ids_for_csv(df_in, token, market, debug=debug)

    # prendi dettagli traccia (batch → ordinato)
    tracks = get_tracks_batch(ids, token, market, debug=debug)
    flat = [flatten_track(t) for t in tracks]
    df_tracks = pd.DataFrame(flat)

    merged = resolved_df.merge(
        df_tracks,
        left_on="resolved_id",
        right_on="id",
        how="left",
        suffixes=("", "_track")
    )

    preferred = [
        "track", "artist", "resolved_id",
        "name", "duration_ms", "explicit", "popularity",
        "preview_url", "is_local", "is_playable", "restriction_reason",
        "album_id", "album_name", "album_release_date", "album_type",
        "album_total_tracks", "artists_names", "artists_ids",
        "available_markets_count",
        "external_isrc", "external_spotify_url", "href", "uri", "type",
        "resolved_by_search", "debug_query", "debug_reason", "skip_reason"
    ]
    ordered = [c for c in preferred if c in merged.columns] + [
        c for c in merged.columns if c not in preferred
    ]
    merged = merged[ordered]

    merged.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"✅ Salvato: {out_csv}")
    print(f"Tracce risolte: {merged['resolved_id'].notna().sum()}/{len(merged)}")


# ---------------------------
# Nuovi helper per artisti & top tracks
# ---------------------------

def search_artist_id(
    artist_name: str,
    token: str,
    market: Optional[str] = None,
    debug: bool = False
) -> Optional[str]:
    """
    Cerca l'ID di un artista dato il nome.
    Ritorna None se non trova nulla.
    """
    if not artist_name:
        return None

    params = {
        "q": artist_name,
        "type": "artist",
        "limit": 1
    }
    if market:
        params["market"] = market

    data = sget(f"{API_BASE}/search", token, params=params, debug=debug)
    items = data.get("artists", {}).get("items", []) or []
    if not items:
        if debug:
            print(f"[artist_search] Nessun risultato per: {artist_name}")
        return None

    return items[0].get("id")


def get_artist_top_tracks(
    artist_id: str,
    token: str,
    market: Optional[str] = "US",
    debug: bool = False
) -> List[Dict[str, Any]]:
    """
    Ritorna la lista di top tracks per un artista (Spotify /v1/artists/{id}/top-tracks).
    """
    params = {}
    if market:
        params["market"] = market

    data = sget(f"{API_BASE}/artists/{artist_id}/top-tracks", token, params=params, debug=debug)
    tracks = data.get("tracks", []) or []
    if debug:
        print(f"[top_tracks] artist_id={artist_id} → {len(tracks)} brani")
    return tracks


# ---------------------------
# Mappatura subgenere -> artisti rappresentativi
# ---------------------------

SUBGENRE_ARTISTS = {

    # -------------------------
    # JAZZ
    # -------------------------
    "Jazz - Bebop": [
        "Bud Powell",
        "Thelonious Monk",
        "Al Haig",
        "Barry Harris",
        "Duke Jordan",
    ],

    "Jazz - Hard Bop": [
        "Horace Silver",
        "Cedar Walton",
        "Tommy Flanagan",
        "Wynton Kelly",
        "McCoy Tyner",
        "Hank Jones",
    ],

    "Jazz - Cool Jazz": [
        "Bill Evans",
        "Dave Brubeck",
        "Lennie Tristano",
        "Paul Bley",
        "Jimmy Rowles",
    ],

    "Jazz - Post-Bop / Modal": [
        "Herbie Hancock",
        "McCoy Tyner",
        "Chick Corea",
        "Keith Jarrett",
        "Kenny Kirkland",
        "Geri Allen",
    ],

    "Jazz - Swing / Traditional": [
        "Art Tatum",
        "Fats Waller",
        "Count Basie",
        "Oscar Peterson",
        "Mary Lou Williams",
    ],

    "Jazz - Avant-Garde / Free Jazz": [
        "Cecil Taylor",
        "Sun Ra",
        "Matthew Shipp",
        "Don Pullen",
        "Craig Taborn",
        "Myra Melford",
    ],

    # -------------------------
    # CLASSICAL
    # -------------------------
    "Classical - Baroque": [
        "Johann Sebastian Bach",
        "Domenico Scarlatti",
        "George Frideric Handel",
    ],

    "Classical - Classical Period": [
        "Wolfgang Amadeus Mozart",
        "Joseph Haydn",
        "Muzio Clementi",
        "Carl Philipp Emanuel Bach",
    ],

    "Classical - Early Romantic": [
        "Ludwig van Beethoven",  # as requested
        "Franz Schubert",
        "Carl Maria von Weber",
    ],

    "Classical - Romantic": [
        "Frédéric Chopin",
        "Franz Liszt",
        "Robert Schumann",
        "Johannes Brahms",
        "Felix Mendelssohn",
        "Anton Rubinstein",
    ],

    "Classical - Late Romantic / Virtuoso": [
        "Sergei Rachmaninoff",
        "Alexander Scriabin",
        "Franz Liszt",
        "Pyotr Ilyich Tchaikovsky",
        "Moritz Moszkowski",
    ],

    "Classical - Impressionist": [
        "Claude Debussy",
        "Maurice Ravel",
        "Erik Satie",
    ],

    "Classical - Modernist / 20th Century": [
        "Igor Stravinsky",
        "Sergei Prokofiev",
        "Dmitri Shostakovich",
        "Béla Bartók",
        "Olivier Messiaen",
    ],

    # -------------------------
    # CONTEMPORARY / CROSSOVER
    # -------------------------
    "Contemporary Classical / Minimalism": [
        "Philip Glass",
        "Steve Reich",
        "Michael Nyman",
        "Max Richter",
        "Ludovico Einaudi",
    ],

    "Neoclassical / Modern Piano": [
        "Nils Frahm",
        "Ólafur Arnalds",
        "Chilly Gonzales",
        "Joep Beving",
        "Alexandre Desplat",
    ],

    "Film Score Piano": [
        "John Williams",
        "Joe Hisaishi",
        "Hans Zimmer",
        "James Newton Howard",
        "Ryuichi Sakamoto",
    ],

    # -------------------------
    # BLUES / OTHER
    # -------------------------
    "Blues Piano / Boogie-Woogie": [
        "Pinetop Perkins",
        "Otis Spann",
        "Meade Lux Lewis",
        "Albert Ammons",
        "Dr. John",
    ],

    "Gospel Piano": [
        "James Cleveland",
        "Kurt Carr",
        "Richard Smallwood",
    ],
}

# ---------------------------
# Costruzione dataset techno
# ---------------------------

def get_artist_info(artist_id: str, token: str, debug: bool = False) -> Dict[str, Any]:
    data = sget(f"{API_BASE}/artists/{artist_id}", token, debug=debug)
    return data

def build_classical_dataset(
    token: str,
    market: Optional[str] = "US",
    tracks_per_artist: int = 5,
    debug: bool = False
) -> pd.DataFrame:
    """
    Per ogni subgenere e artista in SUBGENRE_ARTISTS:
      - trova l'artist_id
      - prende le top tracks
      - costruisce righe con subgenre, artist, track (+ metadati base)
    """
    rows: List[Dict[str, Any]] = []

    for subgenre, artists in SUBGENRE_ARTISTS.items():
        if debug:
            print(f"\n=== Subgenre: {subgenre} ===")

        for artist_name in artists:
            artist_id = search_artist_id(artist_name, token, market=market, debug=debug)
            if not artist_id:
                if debug:
                    print(f"[WARN] Artista non trovato: {artist_name}")
                continue
            artist_info = get_artist_info(artist_id, token, debug=debug)
            spotify_genres = ", ".join(artist_info.get("genres") or [])

            top_tracks = get_artist_top_tracks(artist_id, token, market=market, debug=debug)

            for track in top_tracks[:tracks_per_artist]:
                album = track.get("album") or {}
                artists_track = track.get("artists") or []
                track_artist_name = artists_track[0].get("name") if artists_track else artist_name

                rows.append({
                    "subgenre": subgenre,
                    "artist": track_artist_name,
                    "track": track.get("name"),
                    "spotify_track_id": track.get("id"),
                    "album": album.get("name"),
                    "year": (album.get("release_date") or "")[:4],
                    "popularity": track.get("popularity"),
                    "spotify_genres": spotify_genres,  # generi “ufficiali” Spotify artista

                })

    df = pd.DataFrame(rows)
    return df


# ---------------------------
# CLI
# ---------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Spotify Get Track (singolo o CSV) + Techno dataset"
    )
    ap.add_argument("--id", help="Track ID/URL singolo (usa /v1/tracks/{id})")
    ap.add_argument("--input", "-i", help="CSV con colonne id oppure track,artist")
    ap.add_argument("--out", "-o", default="tracks.csv", help="File di output (CSV o XLSX)")
    ap.add_argument("--market", "-m", default=None, help="Mercato (es. IT, US). Opzionale.")
    ap.add_argument("--limit", type=int, default=None, help="Processa solo le prime N righe (debug)")
    ap.add_argument("--debug", action="store_true", help="Log dettagliati")

    # nuovo flag per dataset classical
    ap.add_argument(
        "--build-classical-dataset",
        action="store_true",
        help="Costruisci un dataset di classical (subgenre, artist, track ...)"
    )

    args = ap.parse_args()

    if not args.id and not args.input and not args.build_classical_dataset:
        ap.error("Specifica --id oppure --input ")

    load_dotenv()
    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise RuntimeError("SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET non trovati nel .env")

    token = get_access_token(client_id, client_secret)

    # Modalità: build classical dataset
    if args.build_classical_dataset:
        market = args.market or "US"
        df = build_classical_dataset(
            token,
            market=market,
            tracks_per_artist=5,
            debug=args.debug
        )

        if args.out.lower().endswith(".xlsx"):
            df.to_excel(args.out, index=False)
        else:
            df.to_csv(args.out, index=False, encoding="utf-8")

        print(f"✅ Dataset classical salvato in {args.out} (righe: {len(df)})")
        return

    # Modalità: singolo ID
    if args.id:
        flat = run_single(args.id, token, args.market, debug=args.debug)
        print(pd.Series(flat).to_string())
    # Modalità: CSV di input
    else:
        run_csv(args.input, args.out, token, args.market, debug=args.debug, limit=args.limit)


if __name__ == "__main__":
    main()
