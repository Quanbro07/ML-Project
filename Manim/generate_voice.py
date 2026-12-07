import asyncio
import re
import sys
from pathlib import Path
import edge_tts

VOICE = "en-US-AndrewNeural"
# Lưu ý: Máy chủ Microsoft hiện rất chập chờn với kênh "en-US-AndrewMultilingualNeural"
# (thường xuyên ngắt kết nối close code 1006 / Timeout ngẫu nhiên và không hỗ trợ chỉnh RATE).
# "en-US-AndrewNeural" là cùng diễn viên lồng tiếng Andrew nhưng chạy trên kênh chuẩn tiếng Anh:
# ổn định 100% và hỗ trợ chỉnh tốc độ RATE = "-4%" chậm rãi chuẩn phong cách 3Blue1Brown.
RATE = "-4%"
MAX_CHUNK_CHARS = 450
TICKS_PER_SECOND = 10_000_000
MP3_BITRATE_BPS = 48_000

OUT_DIR = Path(__file__).parent / "audio"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCENES = {
    "scene1_intro": (
        "The k-Nearest Neighbors algorithm is one of the most intuitive ideas in machine learning. "
        "To classify a new data point, you simply look at its k closest neighbors and take a majority vote. "
        "It is beautifully simple... yet in practice, it suffers from two stubborn flaws. "
        "First, k-NN is a lazy learner. It never builds a summary of the data. "
        "Instead, it memorizes the entire training set and measures the distance to every single point at query time — "
        "costing big O of n per prediction. On a real-time system with millions of records, that quickly becomes a bottleneck. "
        "Second, its accuracy hinges heavily on picking a single, global constant k. "
        "Change k from one, to three, to five, and the predicted class can flip back and forth. "
        "So here is the question: can we keep the geometric intuition of k-NN, while eliminating both of these weaknesses?"
    ),
    "scene2_idea": (
        "In 2003, Gongde Guo and his colleagues proposed an elegant geometric answer called the k-NN Model. "
        "Look closely at how data actually lives in feature space. Points sharing the same class rarely scatter evenly — "
        "they tend to form tight local clusters. Rather than storing all nine blue points here, "
        "imagine replacing the entire cluster with a single representative sphere centered at point d sub i. "
        "To capture the whole neighborhood, we only need four lightweight pieces of information: "
        "the class label, the radius Sim — defined as the distance to the farthest point inside the cluster — "
        "the count Num of how many points it covers, and the center coordinates themselves. "
        "Notice something clever here. The value of k is no longer fixed by hand. "
        "Each region automatically discovers its own optimal local k — equal to Num — adapted directly to the local density of the data."
    ),
    "scene3_algorithm": (
        "So how do we construct this collection of spheres automatically? "
        "We start by computing the pairwise distance matrix across the training set and tagging every data point as ungrouped. "
        "Now, in each iteration, every ungrouped point looks outward in increasing order of distance, "
        "expanding a local sphere as far as it can until it hits a point from a different class. "
        "That gives each point its largest pure local neighborhood. "
        "Next, we pick the single largest neighborhood globally — the one covering the most points. "
        "And what if there is a tie? We break it by choosing the sphere with the smallest radius Sim, "
        "favoring the region with the highest density. "
        "Once chosen, that sphere is added to our model M, and every point inside it is marked as grouped — shown here as hollow shapes. "
        "We simply repeat this greedy cycle on whatever ungrouped points remain. "
        "A second sphere covers eight orange points... then a third... a fourth... until not a single ungrouped point is left. "
        "Out of thirty-six original training points, the entire dataset has now been compressed into just ten spherical representatives."
    ),
    "scene4_pruning": (
        "Take a closer look at those three tiny bold circles along the edges. Each one covers only a single point. "
        "In real data, isolated points like these are often noise or outliers. "
        "To make the model cleaner and more resilient, the paper introduces two pruning mechanisms. "
        "The first is post-pruning with a threshold N. We discard any weak representative covering at most N points — "
        "say, single-point spheres — remove those points from the training set, and rebuild the model once. "
        "Instantly, the representation becomes far cleaner and more compact. "
        "The second mechanism is even more powerful: an error-tolerant degree, r, built directly into sphere expansion. "
        "Imagine a single noisy orange point sitting right inside a blue neighborhood. "
        "When r equals zero — demanding one hundred percent purity — the blue sphere stops prematurely, "
        "shattering the region into tiny fragments and causing severe overfitting. "
        "By setting r to just one, a sphere is allowed to tolerate a single mislabeled point trapped inside, "
        "letting it keep expanding to capture the true surrounding cluster. "
        "In effect, r acts as a geometric regularizer against noise."
    ),
    "scene5_inference": (
        "Once training finishes, we can throw away the raw training data entirely and classify new queries using only these spheres, "
        "following three simple geometric rules. "
        "Rule one: if a test point falls inside exactly one sphere, we immediately assign that sphere's class. "
        "Rule two: if it lands in the overlapping region of two or more spheres with different labels, "
        "we trust the sphere with the largest Num — the neighborhood backed by more training evidence. "
        "And rule three: what if the point lies outside every sphere? "
        "Instead of measuring distance to the centers, we measure distance to each sphere's nearest surface — "
        "simply the center distance minus its radius Sim. Whichever boundary is closest wins the vote."
    ),
    "scene6_outro": (
        "Across six classic UCI benchmarks — including Iris, Wine, Heart, and Diabetes — "
        "k-NN Model reduces the stored data by over ninety percent, speeding up classification by more than ten times "
        "while matching or outperforming both standard k-NN and C5.0 decision trees. "
        "Yet reproducing the paper also reveals an important limitation: "
        "because standard Euclidean distance struggles with categorical and binary features, one-hot encoding can distort these spheres. "
        "Replacing Euclidean distance with heterogeneous metrics like H-E-O-M or Gower distance restores geometric balance "
        "and boosts accuracy on mixed datasets. "
        "Hopefully, this gives you a clear visual intuition for the geometry behind k-NN Model. Thank you for watching!"
    ),
}


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Chia văn bản theo ranh giới câu sao cho mỗi chunk <= max_chars."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if current and len(current) + 1 + len(sent) > max_chars:
            chunks.append(current)
            current = sent
        else:
            current = f"{current} {sent}".strip() if current else sent
    if current:
        chunks.append(current)
    return chunks


async def synthesize_scene(name: str, text: str, force: bool = False) -> float:
    mp3_path = OUT_DIR / f"{name}.mp3"
    srt_path = OUT_DIR / f"{name}.srt"

    if (
        not force
        and mp3_path.exists()
        and srt_path.exists()
        and mp3_path.stat().st_size > 1024
        and srt_path.stat().st_size > 0
    ):
        dur = mp3_path.stat().st_size * 8 / MP3_BITRATE_BPS
        print(f"Skipped (exists): {mp3_path.name} ({dur:.1f}s)")
        return dur

    chunks = split_into_chunks(text)
    submaker = edge_tts.SubMaker()
    audio_parts: list[bytes] = []
    cumulative_bytes = 0

    for idx, chunk_text in enumerate(chunks, 1):
        communicate = edge_tts.Communicate(
            chunk_text, VOICE, rate=RATE, max_retries=5, retry_delay=2.0
        )
        offset_ticks = cumulative_bytes * 8 * TICKS_PER_SECOND // MP3_BITRATE_BPS
        chunk_bytes = 0
        async for msg in communicate.stream():
            if msg["type"] == "audio":
                audio_parts.append(msg["data"])
                chunk_bytes += len(msg["data"])
            elif msg["type"] in ("WordBoundary", "SentenceBoundary"):
                shifted = dict(msg)
                shifted["offset"] = msg["offset"] + offset_ticks
                submaker.feed(shifted)
        cumulative_bytes += chunk_bytes
        if idx < len(chunks):
            await asyncio.sleep(0.3)

    mp3_path.write_bytes(b"".join(audio_parts))
    srt_path.write_text(submaker.get_srt(), encoding="utf-8")
    dur = cumulative_bytes * 8 / MP3_BITRATE_BPS
    print(f"Generated: {mp3_path.name} ({dur:.1f}s, {len(chunks)} chunks) & {srt_path.name}")
    return dur


async def main():
    force = "--force" in sys.argv
    total_sec = 0.0
    for name, text in SCENES.items():
        dur = await synthesize_scene(name, text, force=force)
        total_sec += dur
        await asyncio.sleep(0.5)
    print(f"\nTotal voiceover duration: {int(total_sec // 60)}m {total_sec % 60:.1f}s ({total_sec:.1f}s)")


if __name__ == "__main__":
    asyncio.run(main())