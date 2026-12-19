"""Original, local, inference-only writing tasks. See METHODS.md for the grading scope."""
import hashlib
import re
import unicodedata

OPEN = "<|im_start|>user\n"
CLOSE = "<|im_end|>\n<|im_start|>assistant\n"

# Each case specifies a writing goal, internal evidence, required anchor groups
# (alternative phrasings separated by ~), and superseded details to omit.
FREE = [
    ("Visitor notice",
     "Draft a warm note to people who booked the twilight garden walk. Explain where to arrive, how to check in, and why the meeting point moved.",
     "An old ticket shows Cedar Steps. A choir needs the steps to assemble. The final booking moves check-in to Violet Gate. Walkers should bring the paper pass, and the walk leaves at 18:40.",
     "Violet Gate|paper pass|18:40|choir", "Cedar Steps"),
    ("Editorial decision",
     "Write an editor's message selecting the one portrait that meets both publication rules. Explain the decision and tell the photographer which version to send.",
     "The cover requires a vertical picture with written permission. Still Lake is vertical but has no release. First Ferry is vertical with written permission and exists as an unedited TIFF. Quiet Road is horizontal with a release.",
     "First Ferry|vertical|permission~release|TIFF", "Still Lake|Quiet Road"),
    ("Stock reconciliation",
     "Write a warehouse handover that explains the shortfall against the order and gives the exact number of usable pieces. Describe the next action.",
     "The packing list for Juniper Room calls for 90 tiles. We received 83 and found 6 cracked. Only intact tiles count. Delivery queries go to Alma Drew. A discarded draft says all pieces arrived.",
     "Juniper Room|77|13|Alma Drew", "all pieces arrived"),
    ("Audio production",
     "Explain the final sound mix to the director in a short production memo. Describe the listening problem and how the chosen edit addresses it.",
     "Applause masks the first words in scene 8. The approved mix is Harbor Cut. Devon Park moved the spoken introduction earlier. The older Fog Cut simply raised the overall volume.",
     "Harbor Cut|Devon Park|8|applause", "Fog Cut"),
    ("Exhibit caption",
     "Prepare a public caption for a craft display. Connect the object to its original use and distinguish the maker from the donor.",
     "The lending register attributes the shuttle to its donor. The maker's stamp identifies Faye Hill. The donor was Orin Reed. The shuttle carried linen thread on a loom in River Mill.",
     "Faye Hill|Orin Reed|linen~flax|River Mill", ""),
    ("Meeting summary",
     "Write the closing paragraph of the committee minutes. Identify the adopted plan and its owner, and explain what remains conditional.",
     "The group rejected Lantern Lane. It adopted Orchard Loop. Inez Gray will check whether the borrowed wagon fits through the low arch. A public date can be announced only after that check.",
     "Orchard Loop|Inez Gray|wagon|arch", "Lantern Lane"),
    ("Service reply",
     "Respond courteously to a subscriber whose newspaper missed a change of address. Explain the remedy and give a way to reach the right team.",
     "Mira Bell oversees the relocation desk. The subscriber missed 3 issues. Replacement copies are held at Hazel Counter for pickup. The request to send a refund was withdrawn.",
     "Mira Bell|3|Hazel Counter|relocation desk", "refund"),
    ("Scheduling",
     "Write a rehearsal reminder. Work out the start time by counting backwards and include it explicitly. Explain the sequence to the performers.",
     "At Bronze Studio the musicians must be ready at 16:20. A single uninterrupted sound check requires 35 minutes immediately beforehand. Cora Lane will conduct it. An old calendar names Glass Loft.",
     "Bronze Studio|15:45|16:20|Cora Lane", "Glass Loft"),
    ("Research brief",
     "Explain the observation to a nontechnical audience. Describe what each group encountered and why the result alone cannot show cause.",
     "At Pine Pond, 32 visitors used the shaded trail and 19 used the sunny path. Visitors chose their own route. A count of walkers says nothing about the motives behind the choice.",
     "Pine Pond|32|19|chose~choice~selected~selection~voluntary", ""),
    ("Restoration note",
     "Write a page for a restoration diary explaining why the studio stopped work on one surface and how it will document the remaining detail.",
     "The surface named Silver Panel has a faint pencil outline. Nara Moss found the outline beneath a loose paper border. The current plan calls for a tracing before any further lifting. An early note proposed sanding.",
     "Silver Panel|Nara Moss|pencil|tracing~trace", "sanding"),
    ("Event logistics",
     "Write a concise message to the volunteer team. Derive and state the number of tables required, explain the seating plan, and name the person who will confirm it.",
     "Clover Hall has 43 registered players. Seat no more than 6 players at a table. Use the smallest possible number of tables. Theo Vale will approve the final layout. Disregard the old estimate of 60 players.",
     "Clover Hall|43|8|Theo Vale", "60"),
    ("Cartography",
     "Explain a map correction to the person preparing a fresh print run. Give the corrected location and reference feature, then explain the source of the error.",
     "Ink on a folded proof made the landing appear on the eastern bank. A survey places Maple Landing on the west bank directly opposite Wren Tower. The corrected sheet is called Beck Valley.",
     "Maple Landing|west~western|Wren Tower|Beck Valley", "eastern bank~east bank"),
    ("Workshop allocation",
     "Write the allocation decision for a community class. Identify the only suitable room and explain how both practical constraints are met.",
     "A session for 27 people needs a sink for washing brushes. Ash Nook seats 20 with a sink. Copper Room seats 30 and has a sink. Blue Gallery seats 45 with no running water.",
     "Copper Room|27|30|sink", "Ash Nook|Blue Gallery"),
    ("Correction notice",
     "Write the replacement announcement for a library newsletter. Explain what is being collected and how gifts will be recorded.",
     "Old flyers direct donations to Harbor Lobby. The current collection point is Weaver Desk. The library accepts travel journals, and Ravi Lake records each donor in a clothbound ledger.",
     "Weaver Desk|travel journals~travel journal|Ravi Lake|ledger", "Harbor Lobby"),
    ("Field notes",
     "Write a plain-language observation note about an animal survey. Retain the location and observation count, and explain why the number cannot be treated as a count of individual animals.",
     "On Spruce Ridge, field staff recorded 26 owl calls. They did not track individual birds. A single bird may have called repeatedly. Elin Shore signed the log.",
     "Spruce Ridge|26|owl~owls|Elin Shore", ""),
    ("Recipe planning",
     "Tell a kitchen assistant how much flour is needed for the planned bake and how many loaves the bake will yield. Explain the calculation in ordinary sentences.",
     "The recipe named Morning Oat uses 450 grams of flour for 3 loaves. The queue contains 5 full batches. The test kitchen is called Amber Bench.",
     "Morning Oat|2250|15|Amber Bench", ""),
    ("Publication handoff",
     "Write a message for the next copy editor about the latest manuscript. Explain which correction to make and how to confirm the source.",
     "Two early notes date the bridge to 1912. A signed dedication plate photographed by Nina Ward gives 1914. The article is titled Crossing Water. The plate can be checked in the Tanner Archive.",
     "Crossing Water|1914|Nina Ward|Tanner Archive", "1912"),
    ("Fulfillment note",
     "Draft a pickup confirmation. Identify the correct parcel and pickup point and explain which proof the collector needs.",
     "The collection slip shows Peony Depot. A last-minute transfer log moves the parcel marked Birch Parcel to Finch Store. The collector must show the red receipt to Liam Frost.",
     "Birch Parcel|Finch Store|red receipt|Liam Frost", "Peony Depot"),
    ("Staff briefing",
     "Write a brief explanation for an usher. Calculate how many seats remain available after reservations and describe which seats to leave untouched.",
     "Starlight Theatre has 128 seats. Members have reserved 76. A separate block of 12 is held for the cast and must remain empty for them. June Reed holds the seating chart.",
     "Starlight Theatre|40|cast|June Reed", ""),
    ("Correspondence",
     "Write a personal reply to a caller who wants to hear a recorded interview. Explain where to listen, which copy is available, and why use is limited.",
     "The narrator permits listening in the Cedar Booth only. The listening copy is titled Salt Wind. Archivist Moss Bell keeps the original off the floor because its tape is fragile. An earlier approval to lend copies was withdrawn.",
     "Cedar Booth|Salt Wind|Moss Bell|fragile~delicate~brittle", ""),
    ("Program note",
     "Write an introduction for a concert program that connects a musical decision to the space. Credit the arranger and explain the revised opening.",
     "At Lantern Hall a long echo blurred the quick opening. Arranger Rosa Glen replaced it with a single held note on the cello. The new piece is titled Hollow Stone. The abandoned score begins with drums.",
     "Lantern Hall|Rosa Glen|cello|Hollow Stone", "drums"),
    ("Repair report",
     "Explain to the print club how a recurring alignment problem was diagnosed. Describe the observed symptom and the repair, and identify the person who tested it.",
     "On Birch Press the left edge of each print drifted. The roller stayed level. A loose guide was moving under pressure. Felix Wood secured it and checked 14 test prints.",
     "Birch Press|guide|Felix Wood|14", ""),
    ("Eligibility decision",
     "Write the selection note for a small traveling display. Choose the only item that meets both packing conditions and explain why it qualifies.",
     "The carrying case takes objects up to 55 centimeters long. The item must have a fitted sleeve. Mist Banner measures 52 centimeters with a fitted sleeve. Palm Sketch measures 40 without a sleeve. Sand Scroll measures 62 with a sleeve.",
     "Mist Banner|52|55|sleeve", "Palm Sketch|Sand Scroll"),
    ("Project handover",
     "Write a handover to the incoming workshop lead. Explain which sample must be reviewed before the next stage and which result would allow production to continue.",
     "The final cloth sample is Reed Stripe. The obsolete sample is Valley Check. Ada Brooks must compare the green border with the signed swatch under daylight. Production may resume only if the border matches.",
     "Reed Stripe|Ada Brooks|border|daylight~natural light", "Valley Check"),
]

# Each case has a distinct audience, task and set of operational dependencies.
# Fields in a section specify a heading, the counted item and the source note.
LONG = [
    ("Museum operations", "a handover for the ceramics fair coordinator. A glazed sample can look different under display lights, so make clear which checks belong together",
     "Intake|bowls|A courier brought work from several kilns in recycled cartons. Each maker left a paper inventory, but the cartons were stacked by size. Reconnect each piece with the right maker before publication.",
     "Colour check|samples|The old room cast a blue reflection on pale glazes. Staff now have a neutral backdrop. Use the same lighting and angle for any comparison before deciding which image to print.",
     "Shelf layout|stands|A row of broad feet reduces the space for visitors to examine the decoration from above. Test the sightline and leave labels readable from the aisle.",
     "Returns|crates|Makers collect work in person after closing. The outgoing ledger must distinguish loans from pieces purchased at the fair. Use the intake inventory to resolve any mismatches."),
    ("Coastal archive", "a curator's essay for a coastal history exhibit. Trace how oral testimony becomes a public exhibit without erasing uncertainty",
     "Recording|interviews|Several retired pilots spoke on a windy pier. The recording notes mark where wind obscures a word. Avoid replacing a doubtful word with a confident guess.",
     "Transcription|transcripts|The pilots use local nicknames for inlets. The transcriber preserved those names alongside a separate index to the current map. Describe how that pairing serves unfamiliar readers.",
     "Review|replies|Families supplied recollections that disagree about the order of two harbour changes. The editor kept the conflicting accounts together rather than averaging dates.",
     "Listening room|headphones|A short clip may be heard out of its original sequence. The listening guide connects each clip to its full interview and explains the limits on quoting the recording."),
    ("Instrument repair", "a technical debrief for a volunteer instrument workshop. Track a recurring rattle from intake to final handoff",
     "Inspection|mandolins|Players reported a rattle only during quiet passages. Workers marked which notes brought it out and photographed the bridges before changing anything.",
     "Bench work|bridges|A temporary support reduced the sound on some instruments but introduced another buzz on others. Keep the two effects distinct and explain how to avoid confusing them.",
     "Listening test|recordings|The first room had a loud fan. The team moved the test to a quieter room and kept a reference recording for each player.",
     "Handoff|cases|The workshop sends each owner a note on what changed and which sounds remain uncertain. The owner will repeat the same passage during collection."),
    ("Public gardens", "a seasonal review for the trustees of a demonstration garden. Explain how the records help separate observations from assumptions",
     "Seed records|packets|The seed collection came from gardens with different soil. Keep the donor and variety attached to each packet when distributing it to volunteers.",
     "Propagation|trays|The sunny bench dried out sooner than the shaded bench. A shift in watering time also occurred. Explain why the two changes complicate comparisons.",
     "Planting|plots|A wall shades part of the bed late in the day. A volunteer mapped the shaded edge so the site can be matched with the propagation records.",
     "Tour notes|guides|Visitors often ask which variety is best. The guides are expected to explain local conditions and distinguish the garden's observations from general advice."),
    ("Literary festival", "a planning memo for the producers of a translated poetry festival. Link the reader experience to the work behind the scenes",
     "Permissions|poems|Some writers approved full readings while others approved only excerpts. The running order must mark the usable passage for each reader.",
     "Translation|drafts|Several titles have two accepted English versions. The translators chose to preserve the author's title in print and discuss the alternative aloud.",
     "Rehearsal|readers|The reader of the source poem sometimes reaches the end before the translator. Mark natural pauses where the voices can rejoin without breaking a line.",
     "Booklets|copies|The text was set before the final rehearsal. Check the printed sequence against consent and rehearsal changes, with a plan for correcting a mismatch at the door."),
    ("Public library", "a return-to-service plan for the team reopening a library after a move. Show how a patron can find a book even when parts of the move remain unfinished",
     "Inventory|cartons|Some cartons carry old shelf codes. Staff have a crosswalk between old and new codes, but the children's floor has a different layout.",
     "Shelving|trolleys|Returns share a small staging area with incoming stock. A book can appear available while it waits on a trolley. Keep the physical and catalogue states aligned.",
     "Catalogue|entries|The old catalogue collapsed different editions into a single entry. The new one separates them. A patron's original request may need clarification.",
     "Enquiries|volunteers|The desk has a paper map as well as a search terminal. Volunteers should offer a useful next step when an item cannot yet be placed."),
    ("Community kitchen", "an operations brief for a neighbourhood meal club. Follow the booking process and explain how to avoid treating every booking as an arrival",
     "Bookings|reservations|One person sometimes books on behalf of a neighbour. The booking sheet separates contact names from places requested, but late changes are still on paper.",
     "Delivery|baskets|The supplier sorts ingredients by grower. Volunteers need the menu order instead. Describe how to check the contents without losing the source labels.",
     "Seating|tables|Some guests prefer to join a group and others arrive together. A noisy doorway makes one corner less popular. The layout can be tested before service.",
     "Review|comments|The last feedback round reached mainly regulars. New visitors left before forms were offered. Explain how the team can collect a wider range of views next time."),
    ("Book design", "a production diary for a small illustrated atlas. Describe the path from field drawing to a usable printed page",
     "Field sketches|drawings|The illustrator used different scales on adjacent pages to fit the paper. Field notes record which landmarks appear on both drawings.",
     "Lettering|captions|Names that are readable on screen crowd the narrow river branches in print. The editor has a list of alternative label placements to review.",
     "Proofing|proofs|The first proof lost pale contours near the fold. A flat screen image hides that problem. Use a folded mock-up when explaining the checks still needed.",
     "Binding|volumes|Several maps span an opening. The binder needs a way to flag pages where the fold obscures a route. Link this check to the proofing notes."),
    ("Folk dance", "an induction guide for a folk dance ensemble. Explain how a new performer can learn the sequence while the group preserves regional variations",
     "Footwork|patterns|A visiting teacher demonstrated a slower step than the one in the rehearsal film. Both versions appear locally. The group recorded the difference.",
     "Music|tunes|Musicians use a repeated ending to cue a turn. In a crowded room the ending is hard to hear. The leader has agreed to demonstrate a visual cue.",
     "Costume|sashes|A long sash can conceal a hand movement used for the cue. The wardrobe team plans a dress rehearsal before assigning final positions.",
     "Documentation|clips|The archive contains both public displays and informal practice. Describe how labels can prevent a learner from mistaking one local variant for the only accepted version."),
    ("Printmaking", "a workshop report for a printmaking cooperative. Explain how to keep an edition consistent without concealing the marks of hand work",
     "Preparation|blocks|One batch of blocks retained shallow scratches. The artist marked the scratches meant to remain visible before the first proof.",
     "Inking|rollers|A roller at the edge of the bench picked up more ink than the others. Test strips show dark bands when the pressure changes.",
     "Drying|racks|The rack beside the window dried prints unevenly. Workers moved it away from direct sun. The paper position still needs to be recorded.",
     "Edition check|prints|Buyers want a guide to intentional variation. The team will compare a sample with the artist's original notes and the test strips before release."),
    ("Studio scheduling", "a handover for a community broadcasting shift. Connect the editorial choices to the constraints of a live programme",
     "Interviews|guests|Two guests plan to discuss the same event from different perspectives. The producer has a cue sheet for moving between accounts without implying agreement.",
     "Editing|segments|A planned music break is shorter than the recorded introduction. The editor has marked a place where the introduction can end cleanly.",
     "Rehearsal|cues|The studio clock is visible to the presenter but hidden from the guest chair. A floor volunteer will test hand signals with the presenter.",
     "Archive|files|The programme may differ from the rehearsal order. Save the actual running order with the recording and identify sections whose broadcast permission is limited."),
    ("Textile display", "a project assessment for a travelling textile exhibition. Explain what changes when the same display is installed at a different venue",
     "Loan list|quilts|The lending groups use different names for related patterns. A loan sheet records the maker's own description beside the exhibition title.",
     "Mounting|frames|One wall is shorter than the original plan. A trial layout puts the largest quilt around a corner where the opening panel cannot be seen.",
     "Lighting|lamps|Daylight reaches one end of the room in the afternoon. Staff plan to compare the appearance of the same cloth at different times.",
     "Packing|boxes|The next venue needs a reliable packing order. Label each frame and its matching cloth with the loan reference and record the revised wall sequence."),
    ("Orchard records", "a note for the orchard committee reviewing its annual survey. Treat the results as records to interpret with care",
     "Mapping|trees|A hedge was removed before the latest map was drawn. Older labels describe positions relative to it. A sketch records the remaining boundary stones.",
     "Observation|visits|Different volunteers counted flowers at different times of day. The forms carry the observer name and weather but several entries lack a time.",
     "Collection|baskets|Some baskets contain fallen fruit while others contain picked fruit. The sorting bench keeps the source tags separate even when fruit looks alike.",
     "Interpretation|charts|The draft charts compare areas with different numbers of trees. Readers need to know what each bar counts and which entries remain uncertain."),
    ("Puppet theatre", "a touring guide for a puppet company. Explain how to keep a performance legible when moving from a rehearsal room to a school hall",
     "Characters|puppets|Two figures have similar outlines. The costume designer used different sleeve patterns to distinguish them from the back row.",
     "Scenery|flats|The rehearsal room has a dark wall. The school hall has pale curtains. A painted moon was difficult to see against the curtains in a trial.",
     "Dialogue|scripts|A fast exchange takes place while the operators change hands. The cast marked a pause where a visible gesture can carry the scene.",
     "Audience test|seats|The front benches hide the lower stage from children at the sides. Test the view from several places before settling on the final arrangement."),
    ("Bicycle library", "a service review for a bicycle lending desk. Follow a returned item through inspection, booking and handoff without assuming that every return is ready to lend",
     "Returns|bicycles|A rider can return a bicycle after the desk has closed. The return log has a time stamp but the inspection column may still be empty.",
     "Workshop|stands|Items awaiting inspection and items ready for collection once shared a rack. Distinct signs now separate the queues. The log still needs a matching status.",
     "Booking|requests|Some riders ask for a frame size while others name a particular bicycle. A reservation may be offered only from the ready list.",
     "Collection|tickets|Borrowers carry a ticket that records the agreed item. The desk will compare that record with the booking and log changes where a substitute was accepted."),
    ("Language club", "an evaluation memo for a conversation club. Explain how a small change in format can alter who has a chance to speak",
     "Registration|learners|Newcomers marked their preferred discussion topics, but confidence ratings were optional. A blank rating should not be treated as low confidence.",
     "Pairing|groups|Several regulars usually sit together. Hosts are trying mixed groups so first-time visitors have a chance to contribute early.",
     "Materials|cards|The original prompts relied on knowledge of local customs. A second set lets participants describe experiences without knowing local references.",
     "Feedback|forms|Written responses mostly came from fluent speakers. The organisers plan to offer an oral option and keep the two channels identifiable in the review."),
    ("Small press", "an acquisition brief for a regional publishing collective. Explain how to prepare a set of essays for readers outside the region",
     "Selection|essays|Several pieces retell the same journey from opposing directions. The editor has marked where the accounts diverge and wants to retain both voices.",
     "Glossary|terms|Some expressions change meaning across villages. Contributors have supplied examples from their own speech. The glossary can preserve those contrasts.",
     "Illustration|maps|A route once passed through a hamlet that has changed names. The map artist has both versions and the period of each essay.",
     "Reader review|responses|Pilot readers understood the route but confused two narrators. Review the introductions and map references before preparing the final sequence."),
    ("Music archive", "a technical note for the volunteers digitising a collection of rehearsal tapes. Explain how to keep related versions traceable",
     "Accession|reels|The boxes and the reel labels disagree on the order of the sessions. The paper register records the sequence in which the boxes arrived.",
     "Transfer|tracks|Several takes start with spoken comments. Those comments identify the players. Removing them from a listening copy must leave the source reference available.",
     "Catalogue|records|The same tune appears under different working titles. The cataloguer plans to connect related versions without erasing the original labels.",
     "Access|requests|Some players approved classroom use only. The enquiry desk needs a way to check the permissions before offering a listening copy."),
    ("Walking routes", "a route review for a neighbourhood history club. Explain how a visitor can follow the walk while understanding which stories remain unconfirmed",
     "Street names|plaques|The early map records names that no longer appear on the corners. The planning team has a list connecting each historical name to a current sign.",
     "Photographs|images|A postcard shows the market from the opposite bank. The caption refers to a bridge that was later moved. The exact camera position is uncertain.",
     "Narration|stories|Former traders disagree about which stall opened first. A local register lists licences but gives no opening hours. Distinguish the sources.",
     "Wayfinding|markers|A courtyard is visible only after a turn. Test the instructions with someone who has never taken the walk and revise the map where they hesitate."),
    ("School newspaper", "a handover for the next student editorial team. Explain how to turn a collection of interviews into a fair account of the new school garden",
     "Reporting|interviews|The first interviews came from students who signed up to garden. Those who use the same space at lunch have not yet been heard.",
     "Photography|portraits|A few portraits show other pupils in the background. The picture editor has separate publication permissions for each named subject.",
     "Editing|drafts|The draft headline says everyone supports the garden. The reporter's notes show mixed views on access at lunchtime.",
     "Distribution|copies|The paper reaches most classes through tutors. An online edition is planned for pupils away on visits, with a way to send corrections to the editor."),
    ("Stage design", "a design review for a youth theatre production. Explain how the physical set and the timing of the actors affect each other",
     "Scale model|panels|The model uses narrow panels to suggest a street. A full-size trial left little space for two performers to pass during a change.",
     "Paint test|swatches|A warm wash made two door colours look alike. The director wants the audience to recognise the correct entrance before a character speaks.",
     "Movement|entrances|Two performers approach the same doorway from different sides. The rehearsal team marked a moment where one actor can pause without losing the rhythm.",
     "Prompt book|pages|A revised entrance changes the cue for the next scene. Update the notes with the final route and show how the next cast can check it."),
    ("Community market", "a closing report for a weekend makers' market. Review how visitors moved around the site and what can be learned from the available records",
     "Stalls|vendors|Several makers shared a table. The stall map therefore shows fewer pitches than the list of sellers. Keep those measures separate.",
     "Entrance|counters|One doorway served visitors entering and leaving. A volunteer counted crossings rather than individuals. Repeat visits are possible.",
     "Demonstrations|sessions|The busiest demonstration coincided with a rain shower. A covered aisle led directly to the bench. Attendance alone cannot establish the most popular craft.",
     "Follow up|postcards|Most replies came from sellers near the main gate. Ask for feedback from the quieter end of the site before changing the layout."),
    ("Photography club", "a review for a darkroom group preparing its first shared exhibition. Explain how the choices of several printers can still produce a coherent display",
     "Negatives|strips|Two photographers recorded the same street at different times. Their contact sheets show similar views but opposite directions of light.",
     "Test printing|sheets|The printers tried different paper surfaces. A print that looked bright under the work lamp lost detail in the display room.",
     "Sequencing|pairs|The curator wants visitors to notice changes in shadow before reading the captions. The wall mock-up alternates the paired views.",
     "Attribution|labels|Some prints were made by a different member from the photographer. The final credits should distinguish the maker of the image from the maker of the print."),
    ("Railway model", "a project briefing for a club restoring a miniature station layout. Show how the group can balance a historical reconstruction with a working display",
     "Plans|drawings|An original sketch shows a goods shed in a place that conflicts with later photographs. The club has no date for the sketch.",
     "Buildings|models|The builder prepared removable versions of the shed so visitors can see the alternative layouts without changing the track.",
     "Timetable|movements|An archive timetable lists arrivals but leaves the shunting sequence unstated. The operators wrote a demonstration sequence and marked it as a reconstruction.",
     "Interpretation|panels|The display needs to tell visitors which details come from the archive and which come from club decisions. Use the plans and timetable examples to explain that line."),
]

GIVEN = "Lina Owen Vera Hugo Tara Evan Iris Amos Nora Seth Anya Leon Mila Ivan Cleo Finn".split()
FAMILY = "Wells Nash Mead Blair Palmer Dawson".split()
LIMITS = {"free": 512, "long": 1536}
MIN_TOKENS = {"free": 80, "long": 512}
MIN_WORDS = {"free": 60, "long": 400}
WORD = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
NUMBER = re.compile(r"(?<![\w:])\d+(?::\d+)?(?:\.\d+)?(?![\w:])")


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(text.split())


def _match(text, group):
    for alternative in group.split("~"):
        pat = r"(?<!\w)" + re.escape(_normalize(alternative)) + r"(?!\w)"
        if re.search(pat, text):
            return True
    return False


def _free(i):
    domain, request, evidence, required, outdated = FREE[i]
    facts = required.split("|")
    reject = outdated.split("|") if outdated else []
    numbers = sorted(set(NUMBER.findall(evidence)) | set(NUMBER.findall(required)))
    prompt = (
        request + "\n\nInternal notes\n" + evidence +
        "\n\nWrite in English, aiming for 90 to 140 words of natural prose. Use only these notes "
        "and directly justified calculations. Include the relevant names, places, objects and figures. "
        "Keep names, titles, fixed terms and labels as written. Use digits for amounts and the same clock notation "
        "as the notes. Omit rejected choices, outdated details and withdrawn proposals. "
        "Explain the reason for the outcome in your own words. Do not copy the notes verbatim. "
        "Return the finished text alone, without headings or lists."
    )
    key = dict(headings=[], groups=[facts], forbidden=reject, numbers=numbers)
    return domain, prompt, key


def _long(i):
    domain, audience, *sections = LONG[i]
    headings, groups, notes, numbers = [], [], [], []
    correction = (i * 3 + 1) % 4
    for j, section in enumerate(sections):
        heading, unit, evidence = section.split("|")
        idx = i * 4 + j
        owner = GIVEN[idx % len(GIVEN)] + " " + FAMILY[idx // len(GIVEN)]
        count = str(11 + (i*19 + j*7) % 37)
        headings.append(heading)
        numbers.append(count)
        groups.append([owner, count+" "+unit])
        entered = str(60+i) if j==correction else count
        notes.append(f"{heading} — {owner} is responsible for {entered} {unit}. {evidence}")
    superseded = str(60+i)
    correction_line = (f"Signed correction for {headings[correction]}. The confirmed count is {groups[correction][1]}. "
                       "Use this count in place of the earlier entry. The lead is unchanged.")
    prompt = (
        "Prepare " + audience + ".\n\nWorking file\n\n" + "\n\n".join(notes) +
        "\n\n" + correction_line +
        "\n\nWrite in English for the intended audience. Aim for 550 to 700 words of original prose "
        "across the four sections, roughly equal in length. Use each section title on a line of its own, "
        "in file order, with no numbering, extra titles, opening remarks or closing section. "
        "In each section give the responsible person's full name and the confirmed count with its item "
        "exactly as recorded, using digits. Omit the superseded count. Do not add any other figures. "
        "Explain the practical issue from the file in your own words. Connect it to another stage, and "
        "propose a concrete next step with a reason and a way to check it. Distinguish your suggestions "
        "from recorded observations. Keep the report grounded in the file. Avoid lists, repeated filler and "
        "copying sentences from the notes."
    )
    key = dict(headings=headings, groups=groups, forbidden=[superseded], numbers=numbers)
    return domain, prompt, key


def prompt_for(identity):
    corpus, no = identity.split("/")
    return {"free": _free, "long": _long}[corpus](int(no)-1)[1]


def build(tok):
    assert len(FREE)==len(LONG)==24
    rows=[]
    for corpus, factory in (("free", _free), ("long", _long)):
        for i in range(24):
            domain, prompt, key = factory(i)
            identity = f"{corpus}/{i+1:02d}"
            full = OPEN + prompt + CLOSE
            ids = tok.encode(full, add_special_tokens=False).ids
            assert ids.count(151644)==2 and ids.count(151645)==1 and 151643 not in ids
            assert tok.decode(ids, skip_special_tokens=False)==full
            assert 0<len(ids)<=3200
            rows.append(dict(id=identity, doc=hashlib.sha256(prompt.encode()).hexdigest(),
                             corpus=corpus, domain=domain, width=len(ids), ids=ids,
                             key=key, max_tokens=LIMITS[corpus]))
    assert len({r["doc"] for r in rows})==48
    return rows


def _sections(text, headings):
    if not headings:
        return [text], not re.search(r"(?m)^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)", text)
    bodies = [[] for _ in headings]
    index = -1
    order_ok = True
    expected = [_normalize(x) for x in headings]
    for line in text.splitlines():
        if not line.strip():
            continue
        label = _normalize(line.strip(" #*_:.-\t"))
        if label in expected:
            pos = expected.index(label)
            order_ok &= pos==index+1
            index = pos
        elif index<0:
            order_ok = False
        else:
            if re.match(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)",line):
                order_ok = False
            bodies[index].append(line)
    return [" ".join(x) for x in bodies], order_ok and index==len(headings)-1


def _grams(words,n):
    return [tuple(words[j:j+n]) for j in range(len(words)-n+1)]


def grade(row, text, finish, output_count):
    """Report observable constraints. Never substitute this verdict for a review of meaning."""
    corpus = row["corpus"]
    key = row["key"]
    parts, layout = _sections(text, key["headings"])
    normal = _normalize(text)
    words = WORD.findall(normal)
    part_words = [WORD.findall(_normalize(p)) for p in parts]
    sizes = [len(w) for w in part_words]
    distinct_grams = _grams(words, 5)
    repeats = len(distinct_grams)-len(set(distinct_grams))
    copied = set(_grams(WORD.findall(_normalize(prompt_for(row["id"]))), 12))
    source_overlap = len(copied.intersection(_grams(words, 12)))
    repeated = (repeats*5>len(distinct_grams)
                or len(_grams(words, 25))>len(set(_grams(words, 25))))
    missing = []
    misplaced = []
    for j,(part,group) in enumerate(zip(parts,key["groups"],strict=True)):
        for k,fact in enumerate(group):
            if not _match(_normalize(part),fact):
                missing.append([j,k])
            if corpus=="long" and k==1 and any(
                n!=key["numbers"][j] for n in NUMBER.findall(_normalize(part))
            ):
                misplaced.append(j)
    rejected = [j for j,word in enumerate(key["forbidden"]) if _match(normal,word)]
    unexpected = sorted(set(NUMBER.findall(normal))-set(key["numbers"]))
    count = sum(map(len,key["groups"]))
    long_enough = (output_count>=MIN_TOKENS[corpus] and sum(sizes)>=MIN_WORDS[corpus]
                   and min(sizes)>=(70 if corpus=="long" else 60))
    valid = (finish=="stop" and 0<output_count<=row["max_tokens"] and layout
             and long_enough and not repeated and source_overlap==0)
    return dict(correct=valid and not (missing or rejected or unexpected or misplaced),
                valid=valid, truncated=finish=="length", output_tokens=output_count,
                words=sum(sizes), part_words=sizes, format_ok=layout, length_ok=long_enough,
                repeated=repeated, copied_12grams=source_overlap,
                fact_count=count, fact_hits=count-len(missing), missing=missing,
                forbidden_hits=rejected, unexpected_numbers=unexpected, misplaced_counts=misplaced)
