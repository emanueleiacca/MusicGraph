import os
import sys
import argparse
import subprocess
import tempfile
import zipfile
import requests
import pandas as pd
import yt_dlp
import json

# =========================
# Funzioni utili
# =========================

def check_ffmpeg() -> bool:
    """Verifica se FFmpeg e FFprobe sono disponibili in PATH."""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        subprocess.run(['ffprobe', '-version'], capture_output=True, check=True)
        print("✅ FFmpeg e FFprobe trovati")
        return True
    except Exception:
        print("❌ FFmpeg o FFprobe non trovati")
        return False


def install_ffmpeg_windows() -> str | None:
    """Installa FFmpeg su Windows (solo se richiesto)."""
    try:
        print("📦 Installazione FFmpeg (Windows) in corso...")
        url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
        temp_dir = tempfile.gettempdir()
        zip_path = os.path.join(temp_dir, "ffmpeg.zip")
        extract_path = os.path.join(temp_dir, "ffmpeg")

        print("⬇️ Scaricando FFmpeg...")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            f.write(r.content)

        print("📁 Estraendo FFmpeg...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_path)

        for root, _, files in os.walk(extract_path):
            if "ffmpeg.exe" in files and "ffprobe.exe" in files:
                os.environ["PATH"] = root + os.pathsep + os.environ["PATH"]
                print(f"✅ FFmpeg installato e aggiunto a PATH: {root}")
                return root
        print("❌ Non trovato ffmpeg.exe dopo l'estrazione.")
        return None
    except Exception as e:
        print(f"❌ Errore installazione FFmpeg: {e}")
        return None


def get_ffmpeg_path() -> str | None:
    """Ritorna un percorso FFmpeg valido se esiste."""
    paths = [
        '/usr/bin', '/usr/local/bin',
        'C:\\ffmpeg\\bin',
        'C:\\Program Files\\ffmpeg\\bin'
    ]
    for p in paths:
        if os.path.exists(os.path.join(p, 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg')):
            return p
    return None


def sanitize_filename(name: str) -> str:
    """Rimuove caratteri non validi nei nomi file."""
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, "_")
    return name.strip()[:100]

# =========================
# Download WAV
# =========================

def search_and_download_wav(track: str,
                            artist: str,
                            year: str | None,
                            album: str | None,
                            output_dir: str,
                            ffmpeg_path: str | None) -> str | None:
    """
    Cerca su YouTube e scarica la canzone in formato WAV.
    Usa una sola richiesta yt-dlp (più veloce).
    Ritorna il percorso del file .wav creato oppure None in caso di errore.
    """
    query_parts = [track, artist]
    if year:
        query_parts.append(str(year))
    search_query = "ytsearch1:" + " ".join([q for q in query_parts if q])

    base_filename = f"{sanitize_filename(artist)} - {sanitize_filename(track)}"
    outtmpl = os.path.join(output_dir, base_filename + ".%(ext)s")

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': outtmpl,
        'noplaylist': True,
        'default_search': 'ytsearch',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'keepvideo': False,          # non tenere .webm/.m4a
        'prefer_ffmpeg': True,
        'quiet': False,
        'no_warnings': False,
    }

    if ffmpeg_path:
        ydl_opts['ffmpeg_location'] = ffmpeg_path

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(search_query, download=True)
            if 'entries' in info and info['entries']:
                first = info['entries'][0]
                print(f"🎬 Trovato: {first.get('title', 'N/A')}")
        wav_path = os.path.join(output_dir, base_filename + ".wav")
        if os.path.exists(wav_path):
            print(f"✅ Scaricato (WAV): {track} - {artist}")
            return wav_path
        else:
            print(f"⚠️ Download completato ma .wav non trovato ({wav_path})")
            return None
    except Exception as e:
        print(f"❌ Errore con {track} - {artist}: {e}")
        return None


def download_from_excel(file_path: str, sheet_name: str, output_dir: str, install_both: bool = False):
    """
    Scarica tutti i brani in WAV leggendo un Excel con colonne:
    artist, track, spotify_track_id, album, year, popularity, spotify_genres
    (subgenre viene ignorata).
    Inoltre crea un JSON con le info per ogni file wav.
    """
    # FFmpeg check
    if not check_ffmpeg():
        if install_both and sys.platform == "win32":
            print("⚙️ Tentativo di installazione automatica di FFmpeg...")
            install_ffmpeg_windows()
        else:
            print("❌ FFmpeg non trovato. Installa FFmpeg e riprova.")
            sys.exit(1)

    ffmpeg_path = get_ffmpeg_path()
    os.makedirs(output_dir, exist_ok=True)

    # Carica Excel
    try:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
    except Exception as e:
        print(f"❌ Errore apertura Excel: {e}")
        sys.exit(1)

    # normalizziamo i nomi delle colonne a minuscolo
    df.columns = [str(c).strip().lower() for c in df.columns]

    required_cols = {"artist", "track", "spotify_genres"}
    if not required_cols.issubset(df.columns):
        print("❌ L'Excel deve avere almeno le colonne: 'artist', 'track', 'spotify_genres'")
        print(f"   Colonne trovate: {list(df.columns)}")
        sys.exit(1)

    print(f"🎵 Trovate {len(df)} canzoni in '{sheet_name}'")

    metadata = []
    total = len(df)
    success = 0

    for i, row in df.iterrows():
        artist = str(row.get("artist", "")).strip()
        track = str(row.get("track", "")).strip()
        album = str(row.get("album", "")).strip() if "album" in df.columns else ""
        year = row.get("year", "")
        popularity = row.get("popularity", None)
        spotify_track_id = str(row.get("spotify_track_id", "")).strip() if "spotify_track_id" in df.columns else ""
        spotify_genres = str(row.get("spotify_genres", "")).strip()

        if not artist or not track:
            continue

        print("\n" + "=" * 60)
        print(f"📥 {i+1}/{total}: {artist} - {track}")
        print("=" * 60)

        year_str = ""
        if pd.notna(year) and str(year).strip():
            year_str = str(int(year)) if isinstance(year, (int, float)) else str(year)

        wav_path = search_and_download_wav(
            track=track,
            artist=artist,
            year=year_str,
            album=album,
            output_dir=output_dir,
            ffmpeg_path=ffmpeg_path
        )

        if wav_path:
            success += 1
            metadata.append({
                "file": os.path.basename(wav_path),
                "path": os.path.abspath(wav_path),
                "artist": artist,
                "track": track,
                "album": album,
                "year": int(year) if isinstance(year, (int, float)) and not pd.isna(year) else year_str or None,
                "popularity": int(popularity) if isinstance(popularity, (int, float)) and not pd.isna(popularity) else None,
                "spotify_track_id": spotify_track_id,
                "spotify_genres": spotify_genres
            })

    # Salva JSON con le info dei file wav scaricati
    json_path = os.path.join(output_dir, "tracks_metadata.json")
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        print(f"\n📝 Metadata salvati in: {os.path.abspath(json_path)}")
    except Exception as e:
        print(f"❌ Errore salvataggio JSON metadata: {e}")

    print("\n🎉 DOWNLOAD COMPLETATI 🎉")
    print(f"✅ Successi: {success}/{total}")
    print(f"📂 File salvati in: {os.path.abspath(output_dir)}")

# =========================
# MAIN
# =========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scarica brani da Excel in formato WAV (YouTube).")
    parser.add_argument("--file", default="file.xlsx", help="Percorso del file Excel.")
    parser.add_argument("--sheet", default="LISTA BRANI", help="Nome del foglio Excel.")
    parser.add_argument("--output", default="downloads_wav", help="Cartella di output.")
    parser.add_argument("--install-both", type=bool, default=False, help="Installa FFmpeg e FFprobe (solo Windows).")
    args = parser.parse_args()

    download_from_excel(
        file_path=args.file,
        sheet_name=args.sheet,
        output_dir=args.output,
        install_both=args.install_both
    )
