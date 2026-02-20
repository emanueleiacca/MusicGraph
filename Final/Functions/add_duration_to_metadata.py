import os
import json
import argparse
import yt_dlp

def get_duration_from_youtube(track: str, artist: str, year: str | None = None) -> float | None:
    """
    Usa yt-dlp in modalità metadata (download=False) per ottenere la durata in secondi.
    NON scarica audio, fa solo una richiesta leggera a YouTube.
    """
    query_parts = [track, artist]
    if year:
        query_parts.append(str(year))
    query = " ".join([q for q in query_parts if q])

    ydl_opts = {
        'quiet': True,
        'no_warnings': True,
        'skip_download': True,
        'noplaylist': True,
        'default_search': 'ytsearch1',
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(query, download=False)

        # caso ytsearch1 -> info["entries"][0]
        if "entries" in info and info["entries"]:
            entry = info["entries"][0]
        else:
            entry = info  # fallback, se non è search

        duration = entry.get("duration", None)
        return float(duration) if duration is not None else None

    except Exception as e:
        print(f"⚠️ Impossibile ottenere durata per '{track} - {artist}': {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Aggiunge durata (sec/min) alle tracce nel JSON usando solo metadata YouTube."
    )
    parser.add_argument(
        "--json",
        default="downloads_wav/tracks_metadata.json",
        help="Percorso al file JSON con i metadata dei brani."
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="File JSON di output. Se non specificato, sovrascrive quello originale."
    )
    args = parser.parse_args()

    if not os.path.exists(args.json):
        print(f"❌ File JSON non trovato: {args.json}")
        return

    with open(args.json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        print("❌ Il JSON deve contenere una lista di oggetti (tracce).")
        return

    print(f"🔍 Trovate {len(data)} tracce nel JSON. Richiedo durata a YouTube (solo metadata)...")

    updated = 0
    for item in data:
        artist = item.get("artist", "")
        track = item.get("track", "")
        year = item.get("year", None)

        if not artist or not track:
            print("⚠️ Elemento senza artist/track, salto.")
            continue

        print(f"\n🎧 {artist} - {track} ({year if year else 'no year'})")

        duration_sec = get_duration_from_youtube(track=track, artist=artist, year=year)
        if duration_sec is None:
            print("   ⚠️ Durata non trovata")
            continue

        duration_min = round(duration_sec / 60.0, 2)

        item["duration_seconds"] = round(duration_sec, 2)
        item["duration_minutes"] = duration_min

        print(f"   ✅ Durata: {duration_sec:.2f} sec -> {duration_min:.2f} min")
        updated += 1

    output_path = args.output_json if args.output_json else args.json
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n🎉 Durata aggiunta a {updated} tracce")
    print(f"📂 JSON salvato in: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    main()
