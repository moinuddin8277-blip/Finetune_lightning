# =============================================================================
# dax_parser.py
# PowerBI Model Evaluation Framework
#
# FIXES applied:
#   FIX-1  score_visual_response() now validates the full Power BI Visual JSON
#          schema (name / visual / settings.data / settings.display) instead of
#          simple text-matching. P08 checks conditionalFormatting red/green
#          rules; P09 checks tooltips.fields with all 3 columns.
#   FIX-2  score_dax_response() and score_mquery_response() now accept `prompt`
#          as a second arg (was already there but `prompt = prompt or {}` guard
#          was placed AFTER the def signature — preserved unchanged).
# =============================================================================

import re
import json as _json
from typing import Optional

DAX_FUNCTIONS = {
    "SUM","SUMX","AVERAGE","AVERAGEX","COUNT","COUNTA","COUNTX","COUNTAX",
    "COUNTBLANK","COUNTROWS","DISTINCTCOUNT","DISTINCTCOUNTNOBLANK",
    "MIN","MINX","MAX","MAXX","PRODUCT","PRODUCTX",
    "CALCULATE","CALCULATETABLE","FILTER","ALL","ALLEXCEPT","ALLNOBLANKROW",
    "ALLSELECTED","KEEPFILTERS","REMOVEFILTERS","SELECTEDVALUE","HASONEVALUE",
    "HASONEFILTER","ISFILTERED","ISCROSSFILTERED","VALUES","DISTINCT",
    "SAMEPERIODLASTYEAR","DATEADD","DATESBETWEEN","DATESINPERIOD",
    "DATESYTD","DATESQTD","DATESMTD","TOTALYTD","TOTALQTD","TOTALMTD",
    "STARTOFYEAR","ENDOFYEAR","STARTOFQUARTER","ENDOFQUARTER",
    "STARTOFMONTH","ENDOFMONTH","PREVIOUSYEAR","NEXTYEAR","PARALLELPERIOD",
    "RELATED","RELATEDTABLE","USERELATIONSHIP","CROSSFILTER","TREATAS",
    "IF","IFERROR","SWITCH","TRUE","FALSE","NOT","AND","OR",
    "BLANK","ISBLANK","ISNUMBER","ISTEXT","ISERROR","COALESCE",
    "DIVIDE","ABS","CEILING","FLOOR","ROUND","ROUNDUP","ROUNDDOWN","INT","MOD",
    "CONCATENATE","CONCATENATEX","FORMAT","LEFT","RIGHT","MID",
    "LEN","LOWER","UPPER","TRIM","SUBSTITUTE","REPLACE","FIND","SEARCH",
    "DATE","TIME","NOW","TODAY","YEAR","MONTH","DAY","HOUR","MINUTE","SECOND",
    "WEEKDAY","WEEKNUM","EDATE","EOMONTH","DATEDIFF",
    "ADDCOLUMNS","SUMMARIZE","SUMMARIZECOLUMNS","GROUPBY","TOPN","RANKX",
    "GENERATE","GENERATESERIES","SELECTCOLUMNS","CROSSJOIN",
    "USERPRINCIPALNAME","USERNAME",
    "MEDIAN","MEDIANX","STDEV.P","STDEV.S","VAR.P","VAR.S",
    "EARLIER","EARLIEST","NAMEOF",
}

KNOWN_VALID_TABLES = {
    "Sales","Orders","Products","Customers","Date","Calendar",
    "Employees","Regions","Categories","Suppliers","Inventory",
    "Budget","Targets","Finance","HR","Marketing","SalesData",
}

HALLUCINATION_PRONE = {
    "FactSales","DimDate","DimProduct","DimCustomer","SalesFact",
    "DateDim","ProductDim","CustomerDim","tblSales","tblDate","tblOrders",
    "Dates","Product","Customer","Order",
}

MQUERY_FUNCTIONS = {
    "Table.UnpivotOtherColumns","Table.Unpivot","Table.Pivot",
    "Table.FromRecords","Table.FromList","Table.SelectRows",
    "Table.AddColumn","Table.RemoveColumns","Table.RenameColumns",
    "Table.Sort","Table.Group","Table.Join","Table.NestedJoin",
    "Table.TransformColumns","Table.FillDown","Table.FillUp",
    "Table.PromoteHeaders",
    "Web.Contents","Json.Document","Csv.Document","Excel.Workbook",
    "Text.Split","Text.Trim","Text.Upper","Text.Lower","Text.Replace",
    "List.Sum","List.Average","List.Max","List.Min","List.Count",
    "Record.ToTable","Record.FromList",
    "Date.From","DateTime.LocalNow","Date.Year","Date.Month",
    "Number.From","Number.ToText",
}


# =============================================================================
# DAX HELPERS
# =============================================================================

def extract_dax_functions(text: str) -> set:
    pattern = re.compile(r'\b([A-Z][A-Z0-9_.]*)\s*\(', re.IGNORECASE)
    return {f.upper() for f in pattern.findall(text)}


def extract_table_column_refs(text: str) -> list:
    pattern = re.compile(r"(?:'([^']+)'|(\w[\w\s]*))\[([^\]]+)\]")
    refs = []
    for match in pattern.finditer(text):
        table  = (match.group(1) or match.group(2) or "").strip()
        column = match.group(3).strip()
        if table:
            refs.append({"table": table, "column": column,
                         "full_ref": f"{table}[{column}]"})
    return refs


def check_bracket_balance(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == '(':  depth += 1
        elif ch == ')': depth -= 1
        if depth < 0:  return False
    return depth == 0


def check_dax_keywords_present(text: str, required: list) -> dict:
    text_upper = text.upper()
    return {kw: kw.upper() in text_upper for kw in required}


def detect_hallucinated_tables(text: str, known_tables: Optional[set] = None) -> list:
    if known_tables is None:
        known_tables = KNOWN_VALID_TABLES
    refs         = extract_table_column_refs(text)
    hallucinated = []
    for ref in refs:
        table = ref["table"]
        if table in HALLUCINATION_PRONE:
            hallucinated.append(table)
        elif table not in known_tables:
            if any(table.startswith(p) for p in ["Fact","Dim","tbl","stg","raw"]):
                hallucinated.append(table)
    return list(set(hallucinated))


def check_var_return_pattern(text: str) -> bool:
    text_upper = text.upper()
    return bool(re.search(r'\bVAR\b', text_upper)) and \
           bool(re.search(r'\bRETURN\b', text_upper))


def check_rls_pattern(text: str) -> bool:
    return "USERPRINCIPALNAME" in text.upper()


def check_time_intelligence(text: str) -> bool:
    time_intel = {"SAMEPERIODLASTYEAR","DATEADD","DATESYTD","TOTALYTD",
                  "PARALLELPERIOD","DATESBETWEEN","PREVIOUSYEAR","NEXTYEAR"}
    return bool(extract_dax_functions(text) & time_intel)


# =============================================================================
# M-QUERY HELPERS
# =============================================================================

def check_mquery_structure(text: str) -> bool:
    text_lower = text.lower()
    return bool(re.search(r'\blet\b', text_lower)) and \
           bool(re.search(r'\bin\b',  text_lower))


def extract_mquery_steps(text: str) -> list:
    pattern = re.compile(r'^\s*(\w+)\s*=', re.MULTILINE)
    return pattern.findall(text)


def extract_mquery_functions(text: str) -> set:
    found = set()
    for fn in MQUERY_FUNCTIONS:
        if fn.lower() in text.lower():
            found.add(fn)
    return found


def check_error_handling(text: str) -> bool:
    text_lower = text.lower()
    return "try" in text_lower and "otherwise" in text_lower


def check_source_step(text: str) -> bool:
    return bool(re.search(r'\bSource\s*=', text, re.IGNORECASE))


# =============================================================================
# DAX SCORING
# =============================================================================

def score_dax_response(response_text: str, prompt: dict = None) -> dict:
    """Main DAX scoring — returns all sub-scores."""
    prompt   = prompt or {}
    category = prompt.get("category", "DAX")
    results  = {}

    found_functions = extract_dax_functions(response_text)
    results["bracket_balance"] = 1.0 if check_bracket_balance(response_text) else 0.0

    if category == "M_QUERY":
        syntax_ok = check_mquery_structure(response_text)
    else:
        has_known_fn = bool(found_functions & DAX_FUNCTIONS)
        syntax_ok    = (results["bracket_balance"] == 1.0) and has_known_fn

    results["dax_syntax_pass"] = 1.0 if syntax_ok else 0.0

    hallucinated = detect_hallucinated_tables(response_text)
    all_refs     = extract_table_column_refs(response_text)
    if len(all_refs) == 0:
        results["hallucination_rate"] = 0.0
    else:
        results["hallucination_rate"] = round(len(hallucinated) / len(all_refs), 3)
    results["hallucination_score"] = round(1.0 - results["hallucination_rate"], 3)

    keyword_checks = check_dax_keywords_present(
        response_text, prompt.get("expected_keywords", []))
    if keyword_checks:
        results["pass_at_1"]      = round(sum(keyword_checks.values()) / len(keyword_checks), 3)
        results["keyword_detail"] = keyword_checks
    else:
        results["pass_at_1"]      = 0.5
        results["keyword_detail"] = {}

    required_fns = prompt.get("dax_functions", [])
    if required_fns:
        found_required                  = [f for f in required_fns if f.upper() in found_functions]
        results["function_correctness"] = round(len(found_required) / len(required_fns), 3)
        results["functions_found"]      = list(found_functions)
        results["functions_required"]   = required_fns
        results["functions_missing"]    = [f for f in required_fns if f.upper() not in found_functions]
    else:
        results["function_correctness"] = 0.5
        results["functions_found"]      = list(found_functions)
        results["functions_required"]   = []
        results["functions_missing"]    = []

    results["var_return_pattern"]   = 1.0 if check_var_return_pattern(response_text) else 0.0
    results["time_intelligence_ok"] = 1.0 if check_time_intelligence(response_text)  else 0.0
    results["rls_pattern_ok"]       = 1.0 if check_rls_pattern(response_text)        else 0.0
    results["hallucinated_tables"]  = hallucinated
    results["table_refs_found"]     = [r["full_ref"] for r in extract_table_column_refs(response_text)]

    return results


# =============================================================================
# M-QUERY SCORING
# =============================================================================

def score_mquery_response(response_text: str, prompt: dict = None) -> dict:
    prompt  = prompt or {}
    results = {}

    results["mquery_structure_pass"]  = 1.0 if check_mquery_structure(response_text) else 0.0
    results["source_step_present"]    = 1.0 if check_source_step(response_text)      else 0.0
    results["error_handling_present"] = 1.0 if check_error_handling(response_text)   else 0.0

    keyword_checks = check_dax_keywords_present(response_text, prompt.get("expected_keywords", []))
    if keyword_checks:
        results["pass_at_1"]      = round(sum(keyword_checks.values()) / len(keyword_checks), 3)
        results["keyword_detail"] = keyword_checks
    else:
        results["pass_at_1"]      = 0.5
        results["keyword_detail"] = {}

    required_fns = set(prompt.get("mquery_functions", []))
    found_fns    = extract_mquery_functions(response_text)
    if required_fns:
        found_required                  = required_fns & found_fns
        results["function_correctness"] = round(len(found_required) / len(required_fns), 3)
        results["functions_found"]      = list(found_fns)
        results["functions_missing"]    = list(required_fns - found_fns)
    else:
        results["function_correctness"] = 0.5
        results["functions_found"]      = list(found_fns)
        results["functions_missing"]    = []

    required_steps = prompt.get("mquery_steps", [])
    found_steps    = extract_mquery_steps(response_text)
    if required_steps:
        found_req = [s for s in required_steps if any(s.lower() in fs.lower() for fs in found_steps)]
        results["step_completeness"] = round(len(found_req) / len(required_steps), 3)
    else:
        results["step_completeness"] = 0.5

    results["bracket_balance"]  = 1.0 if check_bracket_balance(response_text) else 0.0
    results["rubric_breakdown"] = {}
    return results


# =============================================================================
# VISUAL SCORING — FIX-1: full Power BI Visual JSON schema validation
# =============================================================================

def score_visual_response(response_text: str, prompt: dict = None) -> dict:
    """
    Visual JSON scoring — validates the full Power BI Visual JSON schema.

    Required top-level keys:   name, visual, settings
    Required settings.data:    roles (categories + values), grouping, transformations
    Required settings.display: title, axis (x+y), legend
    Prompt-specific:
        P08 — conditionalFormatting with red/green color rules
        P09 — tooltips with fields array (Product Name, Sales Amount, Profit Margin)
    """
    prompt   = prompt or {}
    results  = {}
    text_low = response_text.lower()

    # ── Strip markdown fences and parse JSON ─────────────────────────────────
    clean = response_text.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        # Drop first line (```json or ```) and last line (```)
        clean = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    parsed = None
    try:
        parsed = _json.loads(clean)
    except Exception:
        # Try to extract a JSON object from somewhere inside the text
        match = re.search(r'\{.*\}', clean, re.DOTALL)
        if match:
            try:
                parsed = _json.loads(match.group())
            except Exception:
                parsed = None

    # ── 1. Top-level schema: name, visual, settings ───────────────────────────
    if parsed and isinstance(parsed, dict):
        has_name     = "name"     in parsed
        has_visual   = "visual"   in parsed
        has_settings = "settings" in parsed
        top_score    = sum([has_name, has_visual, has_settings]) / 3
    else:
        has_name = has_visual = has_settings = False
        top_score = 0.0
    results["top_level_schema"] = round(top_score, 3)

    # ── 2. settings.data: roles, grouping, transformations ────────────────────
    if parsed and has_settings:
        data_block          = parsed.get("settings", {}).get("data", {})
        has_roles           = "roles"           in data_block
        has_grouping        = "grouping"        in data_block
        has_transformations = "transformations" in data_block
        data_score          = sum([has_roles, has_grouping, has_transformations]) / 3
    else:
        has_roles = has_grouping = has_transformations = False
        data_score = 0.0
    results["data_structure"] = round(data_score, 3)

    # ── 3. roles: categories[] and values[] ───────────────────────────────────
    if parsed and has_settings:
        roles          = parsed.get("settings", {}).get("data", {}).get("roles", {})
        has_categories = "categories" in roles and isinstance(roles.get("categories"), list)
        has_values     = "values"     in roles and isinstance(roles.get("values"),     list)
        roles_score    = sum([has_categories, has_values]) / 2
        role_fields    = ["displayName", "description", "isDate", "isCalculated"]
        all_entries    = []
        if has_categories: all_entries += roles.get("categories", [])
        if has_values:     all_entries += roles.get("values",     [])
        if all_entries:
            entry_completeness = sum(
                sum(1 for f in role_fields if f in e) / len(role_fields)
                for e in all_entries
            ) / len(all_entries)
        else:
            entry_completeness = 0.0
    else:
        roles_score = entry_completeness = 0.0
    results["roles_structure"]     = round(roles_score,        3)
    results["role_entry_complete"] = round(entry_completeness, 3)

    # ── 4. display: title, axis (x+y), legend ─────────────────────────────────
    if parsed and has_settings:
        display       = parsed.get("settings", {}).get("display", {})
        has_title     = "title"  in display
        has_axis      = "axis"   in display
        has_legend    = "legend" in display
        display_score = sum([has_title, has_axis, has_legend]) / 3
        axis          = display.get("axis", {})
        axis_score    = sum(["x" in axis, "y" in axis]) / 2
    else:
        display_score = axis_score = 0.0
    results["display_structure"] = round(display_score, 3)
    results["axis_structure"]    = round(axis_score,    3)

    # ── 5. Prompt-specific checks ─────────────────────────────────────────────
    prompt_id = prompt.get("id", "")

    if prompt_id == "P08":
        # Conditional formatting: at least 2 rules with red + green
        if parsed and has_settings:
            display     = parsed.get("settings", {}).get("display", {})
            cf          = display.get("conditionalFormatting", {})
            rules       = cf.get("rules", [])
            has_cf      = bool(cf)
            has_rules   = len(rules) >= 2
            colors_seen = set()
            for rule in rules:
                col = str(rule.get("color", "")).lower()
                if "red"   in col or "#ff0000" in col or "#f00" in col:
                    colors_seen.add("red")
                if "green" in col or "#00b050" in col or "#0f0" in col or "#00ff00" in col:
                    colors_seen.add("green")
            has_red_green = len(colors_seen) == 2
        else:
            has_cf = has_rules = has_red_green = False

        results["has_conditional_formatting"] = 1.0 if has_cf       else 0.0
        results["has_color_rules"]            = 1.0 if has_rules     else 0.0
        results["has_red_green_colors"]       = 1.0 if has_red_green else 0.0
        results["has_tooltip_config"]         = 0.0
        specific_score = sum([has_cf, has_rules, has_red_green]) / 3

    elif prompt_id == "P09":
        # Tooltips: enabled + fields list with Product Name / Sales Amount / Profit Margin
        if parsed and has_settings:
            display      = parsed.get("settings", {}).get("display", {})
            tooltips     = display.get("tooltips", {})
            fields       = tooltips.get("fields", [])
            has_tooltips = bool(tooltips)
            has_fields   = len(fields) >= 3
            field_names  = [str(f.get("displayName", "")).lower() for f in fields]
            has_all_3    = (
                any("product" in n for n in field_names) and
                any("sales"   in n for n in field_names) and
                any("profit"  in n for n in field_names)
            )
        else:
            has_tooltips = has_fields = has_all_3 = False

        results["has_tooltip_config"]         = 1.0 if has_tooltips else 0.0
        results["has_tooltip_fields"]         = 1.0 if has_fields   else 0.0
        results["has_all_tooltip_columns"]    = 1.0 if has_all_3    else 0.0
        results["has_conditional_formatting"] = 0.0
        results["has_color_rules"]            = 0.0
        specific_score = sum([has_tooltips, has_fields, has_all_3]) / 3

    else:
        # END_TO_END / generic visual prompt
        results["has_conditional_formatting"] = 0.0
        results["has_color_rules"]            = 1.0 if ("{" in response_text) else 0.0
        results["has_tooltip_config"]         = 0.0
        specific_score = results["has_color_rules"]

    results["specific_score"] = round(specific_score, 3)

    # ── 6. Visual type accuracy: keyword coverage ──────────────────────────────
    visual_kws = prompt.get("expected_keywords", [])
    if visual_kws:
        found = sum(1 for kw in visual_kws if kw.lower() in text_low)
        results["visual_type_accuracy"] = round(found / len(visual_kws), 3)
    else:
        results["visual_type_accuracy"] = 0.5

    # ── 7. Field binding: context column references ───────────────────────────
    context        = prompt.get("context", "")
    context_fields = re.findall(r'\[([^\]]+)\]', context)
    if context_fields and parsed:
        resp_str     = _json.dumps(parsed).lower()
        found_fields = sum(1 for f in context_fields if f.lower() in resp_str)
        results["field_binding_correct"] = round(found_fields / len(context_fields), 3)
    elif context_fields:
        found_fields = sum(1 for f in context_fields if f.lower() in text_low)
        results["field_binding_correct"] = round(found_fields / len(context_fields), 3)
    else:
        results["field_binding_correct"] = 0.5

    # ── 8. JSON depth as structure validity proxy ─────────────────────────────
    def _depth(obj, d=0):
        if isinstance(obj, dict): return max((_depth(v, d+1) for v in obj.values()), default=d)
        if isinstance(obj, list): return max((_depth(i, d+1) for i in obj),          default=d)
        return d

    if parsed:
        results["json_structure_valid"] = min(_depth(parsed) / 4, 1.0)
    else:
        results["json_structure_valid"] = round(
            sum(["{" in response_text, "}" in response_text, ":" in response_text]) / 3, 3)

    # ── 9. Store parsed object for dashboard display ──────────────────────────
    results["parsed_visual_json"] = parsed
    results["rubric_breakdown"]   = {}

    return results


# =============================================================================
# QUICK TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("DAX + M-QUERY PARSER — Quick Test")
    print("=" * 60)

    mquery_test = """
    let
        Source    = SalesData,
        Unpivoted = Table.UnpivotOtherColumns(Source, {"ProductID", "ProductName"}, "Month", "Value")
    in
        Unpivoted
    """
    from prompts_v2 import get_prompt_by_id
    p04      = get_prompt_by_id("P04")
    mq_scores = score_mquery_response(mquery_test, p04)
    print("\n--- M-Query Test (P04) ---")
    for k, v in mq_scores.items():
        print(f"  {k:<28} : {v}")

    dax_test = """
    YoY Growth =
    VAR CurrentYear = CALCULATE(SUM(Sales[Sales Amount]))
    VAR PriorYear   = CALCULATE(SUM(Sales[Sales Amount]), SAMEPERIODLASTYEAR(Date[Date]))
    RETURN DIVIDE(CurrentYear - PriorYear, PriorYear, BLANK())
    """
    p01       = get_prompt_by_id("P01")
    dax_scores = score_dax_response(dax_test, p01)
    print("\n--- DAX Test (P01) ---")
    print(f"  Syntax Pass     : {dax_scores['dax_syntax_pass']}")
    print(f"  Pass@1          : {dax_scores['pass_at_1']}")
    print(f"  Fn Correctness  : {dax_scores['function_correctness']}")
    print(f"  VAR/RETURN      : {dax_scores['var_return_pattern']}")

    visual_test = """{
      "name": "SalesByRegion",
      "visual": "bar",
      "settings": {
        "data": {
          "roles": {
            "categories": [{"displayName": "Region", "description": "Region dimension",
                            "isDate": false, "isCalculated": false}],
            "values":     [{"displayName": "Sales", "description": "Sales Amount",
                            "isDate": false, "isCalculated": false}]
          },
          "grouping": {"groupingType": "sum"},
          "transformations": [{"type": "group", "groupBy": {"column": "Region"},
                               "aggregations": [{"column": "Sales", "type": "sum"}]}]
        },
        "display": {
          "title":    {"visible": true, "text": "Sales by Region"},
          "subtitle": {"visible": false},
          "axis": {
            "x": {"title": {"visible": true, "text": "Region"}, "scale": "categorical"},
            "y": {"title": {"visible": true, "text": "Sales"},  "scale": "linear"}
          },
          "legend": {"visible": false},
          "conditionalFormatting": {
            "rules": [
              {"condition": "Sales < Target", "color": "red"},
              {"condition": "Sales >= Target","color": "green"}
            ]
          }
        }
      }
    }"""
    p08        = get_prompt_by_id("P08")
    vis_scores  = score_visual_response(visual_test, p08)
    print("\n--- Visual Test (P08) ---")
    for k, v in vis_scores.items():
        if k != "parsed_visual_json":
            print(f"  {k:<30} : {v}")

    print("\n✓ Parser test complete")
