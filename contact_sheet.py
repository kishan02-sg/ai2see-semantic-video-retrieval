import json

from PIL import Image, ImageDraw, ImageFont, ImageOps

from retrieval import video_files, video_frames


def frames_at_times(path, targets):
    """Resolve rounded answer times to their nearest decoded frames in one pass."""
    targets = sorted(set(targets))
    images = {}
    previous = None
    target_index = 0
    for time_s, frame in video_frames(path):
        while target_index < len(targets) and targets[target_index] <= time_s:
            target = targets[target_index]
            nearest = frame
            if previous is not None and target - previous[0] <= time_s - target:
                nearest = previous[1]
            images[target] = nearest.to_image()
            target_index += 1
        if target_index == len(targets):
            break
        previous = time_s, frame
    if previous is not None:
        for target in targets[target_index:]:
            images[target] = previous[1].to_image()
    return images


def render_contact_sheet(videos, answers_path, output):
    answers = json.loads(answers_path.read_text(encoding="utf-8-sig"))
    found = [answer for answer in answers if answer["status"] == "FOUND"]
    if not found:
        raise ValueError("No answers with frames to render")
    paths = {path.stem: path for path in video_files(videos)}
    targets = {}
    for answer in found:
        targets.setdefault(answer["video_id"], []).append(answer["time_s"])
    images = {video_id: frames_at_times(paths[video_id], times) for video_id, times in targets.items()}

    width, height, caption, gap = 640, 360, 34, 12
    columns = min(2, len(found))
    rows = (len(found) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (width + gap) + gap, rows * (height + caption + gap) + gap), "#191b20")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for position, answer in enumerate(found):
        row, column = divmod(position, columns)
        x, y = gap + column * (width + gap), gap + row * (height + caption + gap)
        video_id, time_s = answer["video_id"], answer["time_s"]
        source = images[video_id][time_s]
        image = ImageOps.contain(source, (width, height))
        left, top = x + (width - image.width) // 2, y + (height - image.height) // 2
        sheet.paste(image, (left, top))
        box = answer.get("box")
        if box and box != [0, 0, source.width, source.height]:
            x0, y0, x1, y1 = box
            sx, sy = image.width / source.width, image.height / source.height
            draw.rectangle(
                (left + x0 * sx, top + y0 * sy, left + x1 * sx - 1, top + y1 * sy - 1),
                outline="#ffd45a", width=3,
            )
        label = f"{answer['id']}  |  {video_id}  |  {time_s:.3f} s  |  score {answer['score']:.4f}"
        if answer.get("view"):
            label += f"  |  {answer['view']}"
        draw.text((x, y + height + 7), label, fill="white", font=font)

    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
