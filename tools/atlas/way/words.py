"""words.py: the sentences on readings, the same in every README of ours: words(text, scroll). No README says who has read what: only that we give no reading. Scrolls of which others have published something get a sentence that says so, with the page. No names, no readings"""
import re
N="We give no reading here."; S="https://scrollprize.org/"; Q="Words of this scroll have been published by others before"; T="Text of this scroll has been published by others before"
TOLD={"PHerc0172":("Words of this scroll and its title have been published by others before","prizes"),"PHerc0139":("The title of this scroll has been published by others before","firstscroll"),"PHercParis4":(T,"firstscroll"),"PHerc1667":(T,"firstscroll"),
    **{"PHerc"+s:(Q,"winners") for s in ("0343","0306B","0125","0257","0358","0211","0846A","0846B","1218","1545")}}
END=(r"Everything is here as it came out\.",r"Everything is here as it came out; nobody has looked it all through\.",r"\*\*Answers of nets, not checked ink\.\*\* A mark here is no proof of a letter: these nets also mark fibres, cracks and the backs of sheets\.")   # where it goes if the README has none
def words(t,scroll):
    b=N[:-1]; t=re.sub(r"\b[Nn]obody has read a text here, and we give no readings\.",N,t); t=re.sub(r"\b[Nn]obody has read a text here\b",b,t); t=re.sub(r"; nobody has read a text in them\.",". "+N,t)
    if scroll in TOLD and "published by others before" not in t:
        x=TOLD[scroll][0]+f"; see [the Vesuvius Challenge's pages]({S}{TOLD[scroll][1]})."; m=re.search(re.escape(b)+r"[^.\n]*\.(\*\*)?",t)
        if m: t=t[:m.end()]+" "+x+t[m.end():]
        else:
            m=next((m for m in (re.search(e,t) for e in END) if m),None)
            if m: t=t[:m.end()]+f" {N} {x}"+t[m.end():]
    if not re.search(r"\bno readings?\b",t):   # every other README says it too
        m=next((m for m in (re.search(e,t) for e in END) if m),None)
        if m: t=t[:m.end()]+f" {N}"+t[m.end():]
    return t
