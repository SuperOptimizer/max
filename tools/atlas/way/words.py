"""words.py: the sentences on readings, the same in every README of ours: words(text, scroll). No README says who has read what: only that we give no reading. Scrolls of which others have published something get a sentence that says so. No names, no readings"""
import re
N="We give no reading here."; V="; see [the Vesuvius Challenge's pages](https://scrollprize.org/)."
TOLD={"PHerc0172":"Words of this scroll and its title have been published by others before","PHerc0343":"Words of this scroll have been published by others before","PHercParis4":"Text of this scroll has been published by others before","PHerc0139":"The title of this scroll has been published by others before"}
END=(r"Everything is here as it came out\.",r"Everything is here as it came out; nobody has looked it all through\.",r"\*\*Answers of nets, not checked ink\.\*\* A mark here is no proof of a letter: these nets also mark fibres, cracks and the backs of sheets\.")   # where it goes if the README has none
def words(t,scroll):
    b=N[:-1]; t=re.sub(r"\b[Nn]obody has read a text here, and we give no readings\.",N,t); t=re.sub(r"\b[Nn]obody has read a text here\b",b,t); t=re.sub(r"; nobody has read a text in them\.",". "+N,t)
    if scroll in TOLD and "published by others before" not in t:
        x=TOLD[scroll]+V; m=re.search(re.escape(b)+r"[^.\n]*\.(\*\*)?",t)
        if m: t=t[:m.end()]+" "+x+t[m.end():]
        else:
            m=next((m for m in (re.search(e,t) for e in END) if m),None); assert m,("no place for the sentence",scroll); t=t[:m.end()]+f" {N} {x}"+t[m.end():]
    return t
