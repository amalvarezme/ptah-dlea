# Reports and quotes

Four tables that support the documented reasons of the paper: two on the first document of each case and two on the second. All are UTF-8 with a header row.

## `report_sources.csv` (Data File S1)

911 rows: the 480 reports read for the paper (`used_in_paper` = `yes`, one for each economy and year) and 431 other documents that were examined and not used.

| Column | Meaning |
|---|---|
| `case` | Economy and year of the origin, such as `DEU-2024` |
| `country_code`, `country`, `year` | Economy and year that the document is about |
| `document`, `publisher`, `issued` | Title, institution, and month of issue |
| `download_link` | Public address of the document; empty for 13 documents that were not used |
| `local_file`, `sha256` | Name and checksum of the copy that was read; the copies are not stored here |

Several economies share one document when the report has a chapter for each.

## `quote_review.csv` (Data File S2)

2,102 rows: every pair of a case and an input on which at least one of the three language models gave a statement, 917 of them on GDP growth (`output`) and inflation (`prices`). The other pairs, up to 6,240, are silences.

| Column | Meaning |
|---|---|
| `movement_in_the_data` | Rise, fall, or stable in the data over the last year; for `output` and `prices`, of their year-on-year growth |
| `quote`, `statement_of_the_majority`, `quarters_covered`, `readers_with_that_statement` | Result of the vote |
| `mark_in_the_paper` | Class of the reason; 527 are `documented`, 232 of them on `output` or `prices` |
| `known_doubt` | Why a quote fits its mark only loosely; filled in 16 rows, all on labor inputs, since the quotes on `output` and `prices` were not reviewed |
| `<model>: ...` | Statement, quarters, kind, and quote of each model, and whether the quote was found in the text |
| `person: ...` | Answers of the person who read a random sample of 100 quotes of the first six inputs: whether the passage speaks of the input and of the economy, the movement, its kind, and the quarters of the year that it covers |
| `human_review` | `right` (46), `economy in doubt` (49: the other answers agree with the models), or `differs` (5); empty in the rows that no person read |
| `human_comment` | Comment of that person, in Spanish |

The person saw each quote with up to 450 characters on either side, without the title of the chapter. That is why the economy is in doubt in 52 rows, three of them among those that differ.

## `second_sources.csv` and `second_quotes.csv`

A second public document for 433 of the 480 cases: the spring European Economic Forecast of the year after for 381 and a national document for 52. Each was issued up to a year after the forecast, so it checks a reason and was not at hand when the forecast was made. The first documents keep their quotes and marks.

- `second_sources.csv`, one row for each case, has the columns of `report_sources.csv`. Three documents have no public link.
- `second_quotes.csv`, 1,789 rows, has the columns of `quote_review.csv` up to the answers of the models, for the 13 inputs together. 548 rows are `documented`. No person read these quotes.

The quotes belong to the institutions that published the reports.
