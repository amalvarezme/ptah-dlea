"""X6: a person checks 100 quotes of the reports without seeing what the readers answered (rule L111, fixed before drawing).

python quote_check.py draw  PACKETS SHEET.xlsx KEY.json     writes the sheet for the person and, apart, the key
python quote_check.py score SHEET.xlsx KEY.json [OUT.json]  scores the filled sheet; OUT also keeps the answers, without the passages
Needs openpyxl.  The sheet holds passages of the reports, so it stays outside the repositories; quote_check.json is the stored OUT."""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED, N, DECOYS, FIRST = 20261223, 100, 6, 5  # FIRST: first row of the sheet with a quote
STATED = ("documented", "states another movement")
INPUT = {"total": "Tasa de desempleo total", "youth": "Tasa de desempleo de los jóvenes", "education": "Tasa de desempleo de trabajadores con baja educación o calificación",
         "participation": "Tasa de participación laboral (o tamaño de la fuerza laboral)", "employment": "Tasa de empleo u ocupación (o número de ocupados)", "long_term": "Desempleo de larga duración"}
NAME = {"AUT": "Austria", "BEL": "Bélgica", "CHE": "Suiza", "CHL": "Chile", "COL": "Colombia", "CYP": "Chipre", "CZE": "Chequia", "DEU": "Alemania", "DOM": "República Dominicana", "FIN": "Finlandia", "GRC": "Grecia",
        "HUN": "Hungría", "ITA": "Italia", "LTU": "Lituania", "MEX": "México", "MKD": "Macedonia del Norte", "MNE": "Montenegro", "NLD": "Países Bajos", "NOR": "Noruega", "PER": "Perú", "POL": "Polonia", "PRT": "Portugal",
        "ROU": "Rumania", "SRB": "Serbia", "SVN": "Eslovenia", "SWE": "Suecia", "TUR": "Turquía", "URY": "Uruguay"}
ROOT = {"AUT": "austria", "BEL": "belgi", "CHE": "swiss|switzerland", "CYP": "cypr", "CZE": "czech", "DEU": "german", "FIN": "finland|finnish", "GRC": "gree", "HUN": "hungar", "ITA": "ital", "LTU": "lithuania", "MKD": "macedonia",
        "MNE": "montenegr", "NLD": "netherlands|dutch", "NOR": "norw", "POL": "poland|polish", "PRT": "portug", "ROU": "romania", "SRB": "serbia", "SVN": "sloven", "SWE": "swed", "TUR": "turk|türk", "CHL": "chile", "COL": "colombia",
        "DOM": "dominican", "MEX": "m[eé]xic", "PER": "per[uú]", "URY": "urugua"}
WORDS = {"total": r"unemploy|jobless|desemple|desocupa|paro\b", "employment": r"(?<!un)employ|\bjobs?\b|(?<!des)(?<!sub)emple|(?<!des)ocupa|work", "participation": r"participa|labou?r force|labou?r supply|work ?force|active population|inactiv|activity rate|fuerza (?:laboral|de trabajo)|tasa de actividad|PEA\b|oferta laboral"}
YES, WAY, SEEN, QUARTERS = ("Sí", "No", "Dudoso"), {"Sube": "rise", "Baja": "fall", "Estable": "stable", "No dice un cambio": None}, ("Observado", "Estimado o proyectado", "No queda claro"), ("0", "1", "2", "3", "4", "No se sabe")
ANSWERS = (("input", "1. ¿Habla de este indicador?", YES), ("economy", "2. ¿Habla de esta economía?", YES), ("way", "3. ¿Qué dice que hizo?", tuple(WAY)), ("seen", "4. ¿Ya había ocurrido?", SEEN), ("quarters", "5. ¿Cuántos de los cuatro trimestres cubre?", QUARTERS))
squeeze = lambda t: re.sub(r"\s+", " ", t).strip()  # noqa: E731


def passage(text, quote, around=450):
    """The quote with what stands before and after it, cut at whole words."""
    text, quote = squeeze(text), squeeze(quote)
    i = text.index(quote)
    j, a, b = i + len(quote), max(0, i - around), i + len(quote) + around
    a, b = (text.find(" ", a) + 1 if a else 0), (text.rfind(" ", j, b) if b < len(text) else len(text))
    return ("… " if a else "") + text[min(a, i):i], quote, text[j:max(b, j)] + (" …" if b < len(text) else "")


def sample(rows, packets, seed=SEED, n=N, decoys=DECOYS):
    """The rows drawn, each with what is shown and, for a decoy, what was changed."""
    rng, pool = random.Random(seed), sorted((r for r in rows if r["class"] in STATED), key=lambda r: (r["case"], r["input"]))
    drawn = rng.sample(pool, n)
    taken = {(r["case"], r["input"]) for r in drawn}
    rest = [r for r in pool if (r["case"], r["input"]) not in taken]
    rng.shuffle(rest)
    out = [r | {"shown_case": r["case"], "shown_input": r["input"], "decoy": None} for r in drawn]
    quotes, wrong = {squeeze(r["quote"]) for r in drawn}, Counter()
    for r in rest:
        quote, co, text = squeeze(r["quote"]), r["case"][:3], " ".join(passage(packets[r["case"]]["text"], r["quote"]))
        if quote in quotes:
            continue
        others = sorted({x["case"] for x in pool if x["document"] == r["document"] and x["case"] != r["case"]})
        others = [c for c in others if not re.search(ROOT[c[:3]], text, re.I)]
        named = r["input"] in WORDS and re.search(WORDS[r["input"]], quote, re.I) and not re.match(r"(est[eao]s?|th(is|ese|at)|it|lo)\b", quote, re.I)  # a sentence that points back may speak of another input
        free = [v for v, w in WORDS.items() if v != r["input"] and not re.search(w, quote, re.I)] if named else []
        if wrong["economy"] < decoys and others and re.search(ROOT[co], text, re.I):
            out.append(r | {"shown_case": rng.choice(others), "shown_input": r["input"], "decoy": "economy"})
        elif wrong["input"] < decoys and free:
            out.append(r | {"shown_case": r["case"], "shown_input": rng.choice(free), "decoy": "input"})
        else:
            continue
        wrong[out[-1]["decoy"]] += 1
        quotes.add(quote)
        if sum(wrong.values()) == 2 * decoys:
            break
    assert len(out) == n + 2 * decoys
    rng.shuffle(out)
    return [{"id": f"C{i:03d}"} | r for i, r in enumerate(out, 1)]


def sheet(chosen, packets, path):
    from openpyxl import Workbook
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    font = lambda **k: Font(name="Arial", size=k.pop("size", 10), **k)  # noqa: E731
    fill = lambda c: PatternFill("solid", fgColor=c)  # noqa: E731
    top, line, blue, yellow = Alignment(wrap_text=True, vertical="top"), Side(style="thin", color="BFBFBF"), fill("1F3864"), fill("FFF9DB")
    book, last = Workbook(), FIRST + len(chosen) - 1
    info, ws = book.active, book.create_sheet("Citas")
    info.title = "Instrucciones"
    done = f"COUNTIF(Citas!$N${FIRST}:$N${last},\"Completa\")"
    text = [
        ("Validación de citas de informes económicos", "title"),
        ("Qué se pide", "head"),
        (f"Leer {len(chosen)} frases de informes públicos (Comisión Europea, CEPAL y organismos nacionales) y anotar qué dice cada una sobre un indicador laboral de una economía en un periodo de un año. Varios modelos de lenguaje ya hicieron esta lectura; su criterio, sin conocer las respuestas de ellos, permite saber si leyeron bien.", None),
        ("Cómo hacerlo", "head"),
        ("Trabaje en la hoja «Citas», solo en las celdas amarillas. Cada una tiene una lista de respuestas. La columna «Estado» indica si la fila está completa. Puede hacerlo en varias sesiones: guarde el archivo y continúe después.", None),
        ("Responda solo con el pasaje que se muestra. No busque el informe ni los datos: la pregunta es qué dice la frase, no si es cierta.", None),
        ("La frase que se evalúa está en la columna «Frase». El «Contexto» sirve para saber de qué economía y de qué periodo se habla.", None),
        ("Algunas filas están equivocadas a propósito (otra economía u otro indicador). Es un control habitual de este tipo de lectura.", None),
        ("Las cinco preguntas", "head"),
        ("1. ¿Habla de este indicador? «Sí» si la frase trata del indicador de la fila. El número de ocupados cuenta como empleo, y el tamaño de la fuerza laboral cuenta como participación.", None),
        ("2. ¿Habla de esta economía? «Sí» si el pasaje se refiere a la economía de la fila. Use «Dudoso» si el pasaje no permite saberlo.", None),
        ("3. ¿Qué dice que hizo? Sube, baja o estable. Un nivel sin cambio («el desempleo es alto») es «No dice un cambio». Si respondió «No» en la pregunta 1, elija «No dice un cambio».", None),
        ("4. ¿Ya había ocurrido? «Observado» si el movimiento ya había pasado al escribirse el informe; «Estimado o proyectado» si el informe lo calcula o lo prevé.", None),
        ("5. ¿Cuántos de los cuatro trimestres cubre? Cuente cuántos trimestres del periodo de la fila abarca el movimiento que describe la frase. Si el pasaje no da un periodo, elija «No se sabe».", None),
        ("Ejemplos de la pregunta 5, con un periodo de 2014T4 a 2015T3", "head"),
        ("«En el segundo trimestre, frente a un año antes» abarca 2014T3 a 2015T2: cubre 3.", None),
        ("«En el primer semestre de 2015» abarca 2015T1 y 2015T2: cubre 2.", None),
        ("«En 2015», como promedio anual, abarca 2015T1 a 2015T4: cubre 3.", None),
        ("«En 2013» no toca el periodo: cubre 0.", None),
        ("Ejemplo de una fila resuelta (inventado)", "head"),
        ("Desempleo total, Austria, 2014T4 a 2015T3. Frase: «The unemployment rate rose to 5.8% in the third quarter of 2015, from 5.6% a year earlier.» Respuestas: Sí, Sí, Sube, Observado, 4.", None),
        ("Sus datos y avance", "head")]
    for i, (t, kind) in enumerate(text, 1):
        c = info.cell(i, 1, t)
        info.merge_cells(start_row=i, start_column=1, end_row=i, end_column=2)
        c.font, c.alignment = font(size=16, bold=True, color="1F3864") if kind == "title" else font(size=12, bold=True, color="1F3864") if kind else font(size=11), top
        info.row_dimensions[i].height = 26 if kind == "title" else 22 if kind else 15.5 * (1 + len(t) // 105)
    at = len(text) + 1
    for i, (label, value) in enumerate((("Nombre", None), ("Fecha de cierre", None), ("¿Ha participado en este estudio? (Sí / No)", None), ("Filas completas", "=" + done), ("Filas por completar", f"={len(chosen)}-{done}")), at):
        a, b = info.cell(i, 1, label), info.cell(i, 2, value)
        a.font, b.font, b.border, b.alignment = font(size=11), font(size=11), Border(line, line, line, line), Alignment(horizontal="left")
        if value is None:
            b.fill = yellow
    info.cell(at + 1, 2).number_format = "yyyy-mm-dd"
    pick = DataValidation(type="list", formula1='"Sí,No"', allow_blank=True)
    info.add_data_validation(pick)
    pick.add(info.cell(at + 2, 2))
    info.column_dimensions["A"].width, info.column_dimensions["B"].width, info.sheet_view.showGridLines = 62, 48, False

    ws["A1"], ws["A2"] = "Citas por validar", "Complete solo las celdas amarillas. La explicación de cada pregunta está en la hoja «Instrucciones»."
    ws["A1"].font, ws["A2"].font = font(size=14, bold=True, color="1F3864"), font(size=10, italic=True)
    heads = ["Fila", "Economía", "Periodo", "Indicador", "Frase", "Contexto (la frase, en negrita)", "Informe", "Fecha del informe", *(a[1] for a in ANSWERS), "Estado", "Comentario (opcional)"]
    for j, (h, w) in enumerate(zip(heads, (7, 13, 12, 20, 46, 72, 22, 11, 14, 14, 15, 16, 17, 12, 30)), 1):
        c = ws.cell(FIRST - 1, j, h)
        c.font, c.fill, c.alignment, c.border = font(bold=True, color="FFFFFF"), blue, Alignment(wrap_text=True, vertical="center", horizontal="center"), Border(line, line, line, line)
        ws.column_dimensions[c.column_letter].width = w
    ws.row_dimensions[FIRST - 1].height = 48
    for i, r in enumerate(chosen, FIRST):
        y, p = int(r["shown_case"][-4:]), packets[r["case"]]
        before, quote, after = passage(p["text"], r["quote"])
        plain, strong = InlineFont(rFont="Arial", sz=10), InlineFont(rFont="Arial", sz=10, b=True)
        rich = CellRichText(*(TextBlock(f, t) for f, t in ((plain, before), (strong, quote), (plain, after)) if t))
        values = [r["id"], NAME[r["shown_case"][:3]], f"{y - 1}T4 a {y}T3", INPUT[r["shown_input"]], quote, rich, p["document"], p["issued"], *[None] * 5, f'=IF(COUNTA(I{i}:M{i})=5,"Completa",IF(COUNTA(I{i}:M{i})=0,"Pendiente","Faltan "&(5-COUNTA(I{i}:M{i}))))', None]
        for j, v in enumerate(values, 1):
            c = ws.cell(i, j, v)
            c.font, c.alignment, c.border = font(bold=j == 1), top, Border(line, line, line, line)
            if 9 <= j <= 13 or j == 15:
                c.fill = yellow
        ws.row_dimensions[i].height = min(400, 13.5 * max(len(before + quote + after) // 72 + 2, len(quote) // 44 + 2))
    for j, (_, _, options) in enumerate(ANSWERS, 9):
        v = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True, showErrorMessage=True, errorTitle="Respuesta no válida", error="Elija una opción de la lista.")
        ws.add_data_validation(v)
        v.add(f"{ws.cell(1, j).column_letter}{FIRST}:{ws.cell(1, j).column_letter}{last}")
    ws.conditional_formatting.add(f"N{FIRST}:N{last}", FormulaRule(formula=[f'$N{FIRST}="Completa"'], fill=fill("D9EAD3")))
    ws.freeze_panes, ws.auto_filter.ref = f"E{FIRST}", f"A{FIRST - 1}:O{last}"
    for w in (info, ws):
        w.page_setup.orientation, w.page_setup.fitToWidth, w.page_setup.fitToHeight, w.sheet_properties.pageSetUpPr.fitToPage = "landscape", 1, 0, True
    ws.print_title_rows = f"{FIRST - 1}:{FIRST - 1}"
    book.properties.creator = book.properties.title = "Validación de citas"
    book.save(path)


def answers(path):
    """What the person wrote, by row, and whether the person took part in the work."""
    from openpyxl import load_workbook
    book = load_workbook(path)
    out = {}
    for row in book["Citas"].iter_rows(min_row=FIRST, values_only=True):
        if row[0]:
            out[row[0]] = {k: None if v is None else str(v).strip().removesuffix(".0") for (k, _, _), v in zip(ANSWERS, row[8:13])} | {"comment": row[14]}
            if bad := [(row[0], k, out[row[0]][k]) for k, _, options in ANSWERS if out[row[0]][k] not in (None, *options)]:
                raise ValueError(f"answers outside the lists: {bad}")
    took = next((r[1] for r in book["Instrucciones"].iter_rows(values_only=True) if r[0] and str(r[0]).startswith("¿Ha participado")), None)
    return out, took


def record(given, key):
    """The answers by row, without the passages, for the repository."""
    return [{k: r[k] for k in ("id", "case", "input", "shown_case", "shown_input", "decoy")} | {"answers": given[r["id"]]} for r in key]


def stored(kept, rows):
    """The answers and the key again, from what record() left and the rows of observed.json."""
    read = {(r["case"], r["input"]): r for r in rows}
    return {r["id"]: r["answers"] for r in kept}, None, [read[r["case"], r["input"]] | {k: v for k, v in r.items() if k != "answers"} for r in kept]


def share(values, economies, seed=0, draws=4000):
    """A mean with the 95% interval of resampled economies."""
    by, rng = {}, random.Random(seed)
    for v, c in zip(values, economies):
        by.setdefault(c, []).append(v)
    groups, means = [by[c] for c in sorted(by)], []
    for _ in range(draws):
        got = [v for _ in groups for v in groups[rng.randrange(len(groups))]]
        means.append(sum(got) / len(got))
    means.sort()
    return {"value": sum(values) / len(values), "ci95": [means[int(.025 * draws)], means[int(.975 * draws)]], "n": len(values)}


def against_others(rows, said):
    """Statement right for its own economy less the share of the statements on the same input of the other economies of the year that are right for it."""
    pool, out = [r for r in rows if r["class"] in STATED and r["quarters"] >= 2], {}
    for (case, v), way in said.items():
        moved = next(r["moved"] for r in rows if r["case"] == case and r["input"] == v)
        near = [r["stated"] == moved for r in pool if r["input"] == v and r["case"][-4:] == case[-4:] and r["case"] != case]
        if near:
            out[case, v] = (way == moved) - sum(near) / len(near)
    return out


def score(given, key, rows, took=None):
    missing = [k["id"] for k in key if any(given.get(k["id"], {}).get(a) is None for a, _, _ in ANSWERS)]
    real, decoys = [k for k in key if not k["decoy"]], [k for k in key if k["decoy"]]
    refused = [k["id"] for k in decoys if k["id"] in given and given[k["id"]][k["decoy"]] in ("No", "Dudoso")]
    out = {"rows": len(key), "missing": missing, "decoys refused": len(refused), "decoys": len(decoys), "took part in the work": took, "usable": not missing and len(refused) >= 10}
    if missing:
        return out
    g, co = [given[k["id"]] for k in real], [k["case"][:3] for k in real]
    tests = {"input": lambda a, k: a["input"] == "Sí", "economy": lambda a, k: a["economy"] == "Sí", "direction": lambda a, k: WAY[a["way"]] == k["stated"], "observed": lambda a, k: a["seen"] == "Observado", "two quarters or more": lambda a, k: a["quarters"] in ("2", "3", "4")}
    parts = {n: [bool(f(a, k)) for a, k in zip(g, real)] for n, f in tests.items()}
    right = [all(x) for x in zip(*parts.values())]
    sure = [i for i, a in enumerate(g) if not {"Dudoso", "No queda claro", "No se sabe"} & set(map(str, a.values()))]
    rest = [all(parts[n][i] for n in parts if n != "economy") for i in range(len(g))]  # added after seeing the answers: the passages shown often left the economy unnamed
    out |= {"right": share(right, co), "right, without the economy (after seeing the answers)": share(rest, co), "right, without the doubtful rows": share([right[i] for i in sure], [co[i] for i in sure]) if sure else None, "parts": {n: share(x, co) for n, x in parts.items()},
            "right by class": {c: share([r for r, k in zip(right, real) if k["class"] == c], [e for e, k in zip(co, real) if k["class"] == c]) for c in STATED if any(k["class"] == c for k in real)}, "wrong rows": [k["id"] for k, r in zip(real, right) if not r]}
    keep = [i for i, a in enumerate(g) if all(parts[n][i] for n in parts if n != "direction") and WAY[a["way"]]]
    for name, said in (("H5 on the checked rows, readers", {(k["case"], k["input"]): k["stated"] for k in real}), ("H5 on the checked rows, person", {(real[i]["case"], real[i]["input"]): WAY[g[i]["way"]] for i in keep})):
        gain = against_others(rows, said)
        out[name] = share(list(gain.values()), [c[:3] for c, _ in gain]) if gain else None
    return out | {"sound": out["usable"] and out["right"]["ci95"][0] >= .8}


def main(step, *paths):
    rows = json.loads((HERE / "observed.json").read_text())["rows"]
    if step == "draw":
        packets, out, key = paths
        if Path(out).exists():
            raise SystemExit(f"{out} exists: it may hold answers, so it is not written again")
        packets = {c["id"]: c for c in json.loads(Path(packets).read_text())}
        chosen = sample(rows, packets)
        sheet(chosen, packets, out)
        Path(key).write_text(json.dumps(chosen, indent=1, ensure_ascii=False))
        print(len(chosen), "rows,", sum(bool(c["decoy"]) for c in chosen), "decoys")
    else:
        given, took = answers(paths[0])
        out = score(given, json.loads(Path(paths[1]).read_text()), rows, took)
        if len(paths) > 2:
            Path(paths[2]).write_text(json.dumps({"score": out, "rows": record(given, json.loads(Path(paths[1]).read_text()))}, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
