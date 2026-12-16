import glob
import os

from conllu import parse_incr

def read_conllu(path):
    sentences =[]
    with open(path, encoding ="utf-8") as f:
        for tokenlist in parse_incr(f):
            words, unsandhied = [], []
            mwt = []
            for tok in tokenlist:
                if not isinstance(tok["id"],int):
                    mwt.append({                    
                        "start": tok["id"][0],      
                        "end": tok["id"][2],       
                        "form": tok["form"]        
                    })  
                    continue
                words.append(tok["form"])
                misc = tok["misc"] or {}
                unsandhied.append(misc.get("Unsandhied", tok["form"]))
            sentences.append({
                "text": tokenlist.metadata.get("text", ""),
                "words": words,
                "unsandhied": unsandhied,
                "mwt": mwt
            })
    return sentences

def surface_positions(text):
    result=[]
    pos=0
    for s in text.split():
        result.append((s, pos))
        pos+=len(s)+1
    return result

def find_junctions(sent):
    junctions = []
    # MWT ko form se dhoondhne ke liye dict: {"prajñāmalā": {...}, ...}
    mwt_by_form = {m["form"]: m for m in sent["mwt"]}

    for tukda, pos in surface_positions(sent["text"]):
        if tukda in mwt_by_form:                       # ye joined word hai
            m = mwt_by_form[tukda]
            subs = sent["words"][m["start"] - 1 : m["end"]]  # andar ke words
            offset = 0
            for sub in subs[:-1]:                      # aakhri word chhod ke
                offset += len(sub)
                junctions.append(pos + offset - 1)     # joint ka letter
    return junctions  

def read_all(root):
    files = glob.glob(os.path.join(root, "*", "*.conllu"))
    print("files:", len(files))
    all_sents = []
    for path in files:
        granth = os.path.basename(os.path.dirname(path))  # folder ka naam
        for sent in read_conllu(path):
            sent["granth"] = granth
            all_sents.append(sent)
    return all_sents

def remove_duplicates(sents):
    seen = set()
    unique = []
    for sent in sents:
        if sent["text"] in seen:
            continue                 # pehle dekh chuke, skip
        seen.add(sent["text"])
        unique.append(sent)
    return unique


if __name__ == "__main__":
    root = "data/raw/sanskrit/dcs/data/conllu/files"
    sents = read_all(root)
    print("total:", len(sents))
    sents = remove_duplicates(sents)
    print("unique:", len(sents))