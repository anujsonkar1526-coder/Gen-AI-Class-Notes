"""Create the original sample handbook as a three-page, raster-only PDF."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SECTIONS = (
    (
        "Rooms and Timings",
        (
            "Hostel gates close at 10:30 pm on weekdays and at 11:30 pm on Saturdays and Sundays. "
            "Students returning after closing time must sign the late-entry register at the security desk.",
            "Each room is shared by two students. Room changes are allowed only once per semester, "
            "through a written request to the hostel warden.",
            "Guests may visit only in the common lounge, between 4 pm and 8 pm. "
            "Guests are not allowed inside student rooms at any time.",
        ),
    ),
    (
        "Meals and Rebates",
        (
            "Breakfast is served from 7 am to 9 am, lunch from noon to 2 pm, and dinner from 7 pm to 9 pm. "
            "Students must bring their hostel identity card to the dining hall.",
            "A meal rebate is available when a student is away for at least five consecutive days. "
            "To claim it, submit a meal rebate form to the mess office at least two days before leaving. "
            "Approved rebates are credited to the next month's mess bill.",
            "Report dietary restrictions to the mess supervisor when you move in. "
            "Packed meals for college events can be requested one day in advance.",
        ),
    ),
    (
        "Rules and Safety",
        (
            "Electric kettles, heaters and induction cooktops are not allowed in rooms. "
            "They will be confiscated and a fine of Rs 1,000 will be charged.",
            "During a fire alarm, use the stairs and gather in the north courtyard. "
            "Report to the duty warden for a headcount and wait for the all-clear before returning inside.",
            "Quiet hours are from 10 pm to 6 am. Keep music and phone calls low, "
            "and report repeated disturbances to the duty warden.",
        ),
    ),
)


def wrapped_lines(draw, paragraph, font, width):
    line = ""
    for word in paragraph.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > width:
            yield line
            line = word
        else:
            line = candidate
    yield line


def make_handbook(output):
    margin = 220
    pages = []
    for page_number, (section, paragraphs) in enumerate(SECTIONS, 1):
        page = Image.new("RGB", (2480, 3508), "#fbfaf6")
        draw = ImageDraw.Draw(page)
        title_font = ImageFont.load_default(size=81)
        body_font = ImageFont.load_default(size=58)
        small_font = ImageFont.load_default(size=44)
        ink = "#192b39"
        draw.text((margin, 220), "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
                  font=small_font, fill=ink)
        draw.line((margin, 310, page.width - margin, 310), fill="#5f7f85", width=5)
        draw.text((margin, 400), f"Section {page_number}: {section}",
                  font=title_font, fill=ink)
        y = 590
        for paragraph in paragraphs:
            for line in wrapped_lines(draw, paragraph, body_font, page.width - 2 * margin):
                draw.text((margin, y), line, font=body_font, fill=ink)
                y += 85
            y += 65
        draw.line((margin, 3100, page.width - margin, 3100), fill="#5f7f85", width=5)
        draw.text((margin, 3170), "Greenfield College Hostel Office", font=small_font, fill=ink)
        draw.text((margin, 3250), f"Page {page_number} of {len(SECTIONS)}",
                  font=small_font, fill=ink)
        pages.append(page)
    pages[0].save(output, save_all=True, append_images=pages[1:], resolution=300, quality=95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("hostel_handbook_scanned.pdf"))
    make_handbook(parser.parse_args().output)
