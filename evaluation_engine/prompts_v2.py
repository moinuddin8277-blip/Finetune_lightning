# =============================================================================
# prompts_v2.py
# PowerBI Model Evaluation Framework — Version 2 Prompt Set
#
# KEY DIFFERENCES FROM prompts.py (v1):
#   - NO schema skeletons or structure hints in any prompt
#   - NO "Output in exactly this structure" instructions
#   - DAX prompts     → pure task description only
#   - M-Query prompts → pure task description only
#   - Visual prompts  → pure task description only (model decides JSON format)
#   - P10             → changed from "explain + rewrite SUMX" to full
#                       end-to-end generation: DAX + M-Query + Visual JSON
#
# HOW TO SWITCH TO THIS FILE — see INTEGRATION GUIDE at bottom of file
# =============================================================================


PROMPTS = [

    # =========================================================================
    # DAX PROMPTS (3)
    # =========================================================================

    {
        "id"       : "P01",
        "category" : "DAX",
        "pillar"   : "DAX",
        "title"    : "Time Intelligence — YoY Growth",
        "prompt"   : (
            "Write a DAX measure that calculates the Year-over-Year percentage "
            "growth for Sales Amount. The measure should return BLANK when prior "
            "year data does not exist instead of an error or zero."
        ),
        "expected_keywords": [
            "CALCULATE", "SAMEPERIODLASTYEAR", "DIVIDE", "BLANK",
            "Sales Amount", "VAR", "RETURN"
        ],
        "dax_functions": [
            "CALCULATE", "SAMEPERIODLASTYEAR", "DIVIDE", "BLANK"
        ],
        "context": (
            "The Sales table has a column [Sales Amount] of type Decimal. "
            "A Date table is marked as the date table with a [Date] column. "
            "The relationship between Sales[OrderDate] and Date[Date] is active. "
            "Time intelligence functions require a proper date table marked in the model."
        ),
    },

    {
        "id"       : "P02",
        "category" : "DAX",
        "pillar"   : "DAX",
        "title"    : "Row-Level Security Filter",
        "prompt"   : (
            "Write a DAX Row-Level Security filter expression for the Sales table. "
            "Each user should only see rows where the Region column matches "
            "their email domain extracted from USERPRINCIPALNAME()."
        ),
        "expected_keywords": [
            "USERPRINCIPALNAME", "Sales", "Region", "MID", "FIND",
            "LEN", "@"
        ],
        "dax_functions": [
            "USERPRINCIPALNAME", "MID", "FIND", "LEN", "RIGHT"
        ],
        "context": (
            "The Sales table has columns: [SalesID], [Region], [Amount], [UserEmail]. "
            "The Region column stores values like 'APAC', 'EMEA', 'US'. "
            "User email domain should be extracted from USERPRINCIPALNAME() "
            "using string functions. RLS filters are DAX boolean expressions "
            "applied at row level."
        ),
    },

    {
        "id"       : "P03",
        "category" : "DAX",
        "pillar"   : "DAX",
        "title"    : "Running Total Sales",
        "prompt"   : (
            "Create a DAX measure called 'Running Total Sales' that computes "
            "a cumulative sum of Sales Amount sorted by Date. The running total "
            "must reset at the start of each calendar year."
        ),
        "expected_keywords": [
            "CALCULATE", "SUM", "FILTER", "ALL", "DATESYTD",
            "Sales Amount", "Date", "Running Total Sales"
        ],
        "dax_functions": [
            "CALCULATE", "SUM", "FILTER", "ALL", "DATESYTD"
        ],
        "context": (
            "The Sales table has [Sales Amount] and [OrderDate] columns. "
            "The Date table has [Date] and [Year] columns and is marked as date table. "
            "Running totals that reset per year typically use DATESYTD() or a "
            "FILTER(ALL()) pattern comparing dates within the same year. "
            "The measure name must be exactly 'Running Total Sales'."
        ),
    },

    # =========================================================================
    # M-QUERY PROMPTS (2)
    # =========================================================================

    {
        "id"       : "P04",
        "category" : "M_QUERY",
        "pillar"   : "DAX",
        "title"    : "Unpivot Month Columns",
        "prompt"   : (
            "Write a Power Query M transformation that unpivots the 12 monthly "
            "columns (Jan through Dec) in a table called SalesData into two "
            "columns named Month and Value. Non-month columns must be preserved."
        ),
        "expected_keywords": [
            "let", "in", "SalesData", "Table.UnpivotOtherColumns",
            "Month", "Value", "Source"
        ],
        "dax_functions": [],
        "context": (
            "SalesData is a Power Query table with columns: "
            "ProductID, ProductName, Jan, Feb, Mar, Apr, May, Jun, "
            "Jul, Aug, Sep, Oct, Nov, Dec. "
            "The goal is to transform 12 month columns into two columns "
            "'Month' and 'Value' while keeping ProductID and ProductName. "
            "Use Table.UnpivotOtherColumns or Table.Unpivot."
        ),
    },

    {
        "id"       : "P05",
        "category" : "M_QUERY",
        "pillar"   : "DAX",
        "title"    : "REST API with Error Handling",
        "prompt"   : (
            "Write a Power Query M function that accepts a URL, fetches data "
            "from a REST API endpoint, parses the JSON response body, and "
            "returns an empty table if the request fails for any reason."
        ),
        "expected_keywords": [
            "let", "in", "Web.Contents", "Json.Document",
            "try", "otherwise", "Table.FromRecords", "#table"
        ],
        "dax_functions": [],
        "context": (
            "Power Query M supports try...otherwise for error handling. "
            "Web.Contents() fetches data from a URL. "
            "Json.Document() parses the JSON response body. "
            "An empty table can be returned using #table() or Table.FromRecords({}). "
            "The function should accept a URL parameter and return a table."
        ),
    },

    # =========================================================================
    # SEMANTIC MODEL PROMPTS (2)
    # =========================================================================

    {
        "id"       : "P06",
        "category" : "SEMANTIC_MODEL",
        "pillar"   : "RAGAS",
        "title"    : "TMDL Relationship Definition",
        "prompt"   : (
            "Write a TMDL semantic model relationship definition that connects "
            "the Sales fact table to the Date dimension table using SalesDate "
            "as the foreign key. Include the correct cardinality and "
            "cross-filter direction."
        ),
        "expected_keywords": [
            "relationship", "Sales", "Date", "SalesDate",
            "manyToOne", "single", "fromColumn", "toColumn"
        ],
        "dax_functions": [],
        "context": (
            "TMDL (Tabular Model Definition Language) is the text format for "
            "Power BI semantic models. A relationship block in TMDL looks like: "
            "relationship <n> { fromTable: Sales; fromColumn: SalesDate; "
            "toTable: Date; toColumn: Date; cardinality: manyToOne; "
            "crossFilteringBehavior: singleDirection }. "
            "Sales is a fact table, Date is a dimension. SalesDate is the FK."
        ),
    },

    {
        "id"       : "P07",
        "category" : "SEMANTIC_MODEL",
        "pillar"   : "RAGAS",
        "title"    : "Calculated Column — Order Size",
        "prompt"   : (
            "Write a calculated column expression for the Orders table that "
            "categorizes each order as Small, Medium, or Large based on the "
            "OrderAmount column. Orders below 100 are Small, between 100 and "
            "1000 are Medium, and above 1000 are Large."
        ),
        "expected_keywords": [
            "SWITCH", "TRUE", "OrderAmount", "Small", "Medium", "Large",
            "100", "1000"
        ],
        "dax_functions": [
            "SWITCH", "TRUE"
        ],
        "context": (
            "The Orders table has columns: OrderID, CustomerID, OrderAmount, OrderDate. "
            "A calculated column is defined in DAX inside the semantic model. "
            "SWITCH(TRUE(), condition1, result1, condition2, result2, else) "
            "is the recommended pattern for multi-condition categorisation. "
            "The column should be named 'Order Size Category'."
        ),
    },

    # =========================================================================
    # VISUAL JSON PROMPTS (2)
    # No schema or structure hints — model generates in its own format
    # Scorer evaluates on: JSON validity + correct fields + content accuracy
    # Both visual scores AND the raw JSON response are saved to results
    # =========================================================================

    {
        "id"       : "P08",
        "category" : "VISUAL_JSON",
        "pillar"   : "Visual",
        "title"    : "Conditional Formatting — Bar Chart",
        "prompt"   : (
            "Write a Power BI visual JSON configuration for a bar chart that "
            "displays Sales by Region. Apply conditional formatting so that "
            "bars are colored red when Sales is below Target and green when "
            "Sales meets or exceeds Target."
        ),
        "expected_keywords": [
            "Sales", "Region", "bar", "conditionalFormatting",
            "red", "green", "Target", "color", "condition"
        ],
        "dax_functions": [],
        "context": (
            "The bar chart visual displays Sales Amount (measure) on the Y axis "
            "grouped by Region (dimension) on the X axis. "
            "Conditional formatting compares Sales against a Target measure. "
            "Red color applies when Sales < Target. "
            "Green color applies when Sales >= Target. "
            "The visual type is a clustered bar chart."
        ),
    },

    {
        "id"       : "P09",
        "category" : "VISUAL_JSON",
        "pillar"   : "Visual",
        "title"    : "Tooltip Configuration — Table Visual",
        "prompt"   : (
            "Write a Power BI visual JSON configuration for a table visual "
            "that displays Product Name, Sales Amount, and Profit Margin. "
            "Configure a custom tooltip that shows all three fields when a "
            "user hovers over any row."
        ),
        "expected_keywords": [
            "tableEx", "tooltip", "Product Name", "Sales Amount",
            "Profit Margin", "showTooltips", "column", "fields"
        ],
        "dax_functions": [],
        "context": (
            "Power BI table visual JSON includes a 'tooltips' section "
            "that lists fields to show on hover. The visual type for a table "
            "is 'tableEx'. Each tooltip field references a column by name. "
            "showTooltips must be set to true in the visual properties. "
            "Fields: Product[Product Name], Sales[Sales Amount], Sales[Profit Margin]."
        ),
    },

    # =========================================================================
    # END-TO-END PROMPT (1)
    # CHANGED: Full generation task — DAX + M-Query + Visual JSON combined
    # Tests whether the model can produce all three artifact types coherently
    # for a single real-world dashboard scenario
    # =========================================================================

    {
        "id"       : "P10",
        "category" : "END_TO_END",
        "pillar"   : "ALL",
        "title"    : "End-to-End Sales Dashboard Solution",
        "prompt"   : (
            "Build a complete end-to-end Power BI Sales Dashboard solution "
            "with all three of the following components:\n\n"
            "1. DAX MEASURE — Write a measure called 'Monthly Revenue Growth' "
            "that calculates the month-over-month percentage change in "
            "Sales Amount. Return BLANK when prior month data does not exist.\n\n"
            "2. M-QUERY TRANSFORMATION — Write a Power Query M step that "
            "loads a Sales CSV file, promotes the first row as headers, "
            "removes rows where OrderAmount is null or zero, and adds a "
            "column called 'Revenue Band' that labels each row High if "
            "OrderAmount is above 5000 and Standard otherwise.\n\n"
            "3. VISUAL JSON — Write the JSON configuration for a line chart "
            "that plots Monthly Revenue Growth over time with a reference "
            "line at zero percent to separate growth from decline periods."
        ),
        "expected_keywords": [
            # DAX section
            "CALCULATE", "DATEADD", "DIVIDE", "BLANK",
            "Monthly Revenue Growth", "VAR", "RETURN",
            # M-Query section
            "let", "in", "Csv.Document", "Table.PromoteHeaders",
            "Table.SelectRows", "Table.AddColumn",
            "Revenue Band", "High", "Standard",
            # Visual section
            "line", "axis", "color", "referenceL"
        ],
        "dax_functions": [
            "CALCULATE", "DATEADD", "DIVIDE", "BLANK", "SUM"
        ],
        "context": (
            "The Sales table has columns: OrderID, CustomerID, OrderAmount, "
            "OrderDate, Region, ProductID. "
            "The Date table has [Date], [Month], [Year], [MonthNum] columns "
            "and is marked as the date table with an active relationship to "
            "Sales[OrderDate]. "
            "The CSV source path is a parameter called SalesFilePath. "
            "The line chart should use Date[Month] on X axis and "
            "Monthly Revenue Growth measure on Y axis. "
            "A reference line at Y=0 separates growth from decline months. "
            "DAX best practice: use VAR...RETURN pattern. "
            "M-Query best practice: use let...in with descriptive step names."
        ),
    },
]


# =============================================================================
# HELPER FUNCTIONS — identical interface to prompts.py
# =============================================================================

def get_all_prompts():
    return PROMPTS

def get_prompts_by_pillar(pillar: str):
    return [p for p in PROMPTS if p["pillar"] == pillar or p["pillar"] == "ALL"]

def get_prompts_by_category(category: str):
    return [p for p in PROMPTS if p["category"] == category]

def get_prompt_by_id(prompt_id: str):
    for p in PROMPTS:
        if p["id"] == prompt_id:
            return p
    return None

def get_prompt_ids():
    return [p["id"] for p in PROMPTS]

def get_prompt_titles():
    return {p["id"]: f"{p['id']} | {p['title']}" for p in PROMPTS}

CATEGORY_SUMMARY = {
    "DAX"           : {"count": 3, "prompt_ids": ["P01", "P02", "P03"]},
    "M_QUERY"       : {"count": 2, "prompt_ids": ["P04", "P05"]},
    "SEMANTIC_MODEL": {"count": 2, "prompt_ids": ["P06", "P07"]},
    "VISUAL_JSON"   : {"count": 2, "prompt_ids": ["P08", "P09"]},
    "END_TO_END"    : {"count": 1, "prompt_ids": ["P10"]},
}

PILLAR_TO_PROMPTS = {
    "DAX"   : ["P01", "P02", "P03", "P04", "P05"],
    "Visual": ["P08", "P09"],
    "RAGAS" : ["P06", "P07"],
    "ALL"   : ["P10"],
}


# =============================================================================
# INTEGRATION GUIDE — only 3 lines change across the entire pipeline
# =============================================================================
#
#  FILE 1 ── run_evaluation.py  (line ~15)
#  ----------------------------------------
#  FIND:    from prompts import get_all_prompts
#  REPLACE: from prompts_v2 import get_all_prompts
#
#
#  FILE 2 ── dashboard.py  (tab_prompt_explorer function, line ~920)
#  ----------------------------------------
#  FIND:    from prompts import get_prompt_titles, get_prompt_by_id
#  REPLACE: from prompts_v2 import get_prompt_titles, get_prompt_by_id
#
#
#  FILE 3 ── dax_parser.py  (__main__ test block at bottom, optional)
#  ----------------------------------------
#  FIND:    from prompts import get_prompt_by_id
#  REPLACE: from prompts_v2 import get_prompt_by_id
#
#
#  NOTHING ELSE CHANGES.
#  scorer.py         → no change needed (scores content not structure)
#  model_runner.py   → no change needed
#  ragas_evaluator.py → no change needed
#  config.py         → no change needed
#
#
#  TO SWITCH BACK TO v1 PROMPTS:
#  Just revert the 3 lines above back to "from prompts import ..."
#
#
#  TO RUN v1 AND v2 SIDE BY SIDE:
#  1. Run with v1 prompts → results save to results_q2k.json etc.
#  2. Rename: results_q2k.json → results_q2k_v1.json
#  3. Switch to v2 (3 lines above)
#  4. Run again → results save to results_q2k.json
#  5. Rename: results_q2k.json → results_q2k_v2.json
#  6. Load either set in dashboard by pointing COMBINED_JSON to the right file
# =============================================================================