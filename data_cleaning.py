
import pandas as pd


# ============================================================
# 1. Load raw datasets
# ============================================================

sheds = pd.read_csv(
    "Active_Sheds2.csv",
    dtype={"BIN Number": str, "Job Number": str}
)

nycha = pd.read_csv(
    "NYCHA_Residential_Addresses_20261103.csv",
    dtype={"BIN": str, "BUILDING #": str}
)

print("\n1. Original datasets")
print("Sheds shape:", sheds.shape)
print("NYCHA shape:", nycha.shape)


# ============================================================
# 2. Inspect data quality
# ============================================================

print("\n2. Data quality inspection")

print("\nMissing values in sheds:")
print(sheds.isna().sum())

print("\nMissing values in NYCHA:")
print(nycha.isna().sum())

print("\nDuplicate rows in sheds:",
      sheds.duplicated().sum())

print("Duplicate rows in NYCHA:",
      nycha.duplicated().sum())

# Remove exact duplicate rows, if any
sheds = sheds.drop_duplicates().copy()
nycha = nycha.drop_duplicates().copy()


# ============================================================
# 3. Standardize building identifiers
# ============================================================

sheds = sheds.rename(columns={"BIN Number": "BIN"})

sheds["BIN"] = sheds["BIN"].str.strip()
nycha["BIN"] = nycha["BIN"].str.strip()

# Check that BINs are valid seven-digit identifiers
assert sheds["BIN"].str.fullmatch(r"\d{7}").fillna(False).all()
assert nycha["BIN"].str.fullmatch(r"\d{7}").fillna(False).all()

print("\n3. Unique building identifiers")

print("Sheds unique BINs:",
      sheds["BIN"].nunique())

print("NYCHA unique BINs:",
      nycha["BIN"].nunique())


# ============================================================
# 4. Match sidewalk sheds with NYCHA buildings
# ============================================================

shed_bins = set(sheds["BIN"])
nycha_bins = set(nycha["BIN"])

matched_bins = shed_bins.intersection(nycha_bins)

matched_sheds = sheds[
    sheds["BIN"].isin(matched_bins)
].copy()

print("\n4. BIN matching")

print("Matched buildings:",
      len(matched_bins))

print("Matched shed records:",
      len(matched_sheds))


# ============================================================
# 5. Filter Local Law 11 records
# ============================================================

ll11 = matched_sheds[
    matched_sheds["activity"] == "Local Law 11"
].copy()

print("\n5. Local Law 11 filtering")

print("LL11 permit records:", len(ll11))
print("LL11 unique buildings:", ll11["BIN"].nunique())


# ============================================================
# 6. Select and standardize relevant shed variables
# ============================================================

ll11 = ll11[
    [
        "BIN",
        "Job Number",
        "Borough Name",
        "First Permit Date",
        "Current Date",
        "Age",
        "Sidewalk Shed/Linear Feet",
        "Latitude Point",
        "Longitude Point"
    ]
].copy()

ll11 = ll11.rename(columns={
    "Job Number": "job_number",
    "Borough Name": "shed_borough",
    "First Permit Date": "first_permit_date",
    "Current Date": "snapshot_date",
    "Age": "reported_age_days",
    "Sidewalk Shed/Linear Feet": "shed_length_ft",
    "Latitude Point": "shed_latitude",
    "Longitude Point": "shed_longitude"
})

# Convert dates
ll11["first_permit_date"] = pd.to_datetime(
    ll11["first_permit_date"],
    format="%m/%d/%Y",
    errors="raise"
)

ll11["snapshot_date"] = pd.to_datetime(
    ll11["snapshot_date"],
    format="%m/%d/%Y",
    errors="raise"
)

# Convert numerical variables
numeric_columns = [
    "shed_length_ft",
    "reported_age_days",
    "shed_latitude",
    "shed_longitude"
]

for col in numeric_columns:
    ll11[col] = pd.to_numeric(
        ll11[col],
        errors="raise"
    )

# Calculate elapsed days independently
ll11["calculated_age_days"] = (
    ll11["snapshot_date"] - ll11["first_permit_date"]
).dt.days

# Compare reported and calculated ages
ll11["age_difference_days"] = (
    ll11["calculated_age_days"]
    - ll11["reported_age_days"]
)

print("\n6. Age consistency")

print(
    ll11["age_difference_days"].value_counts()
)

# Validate relevant numerical values
assert ll11["shed_length_ft"].notna().all()
assert ll11["shed_length_ft"].gt(0).all()
assert ll11["reported_age_days"].ge(0).all()
assert ll11["calculated_age_days"].ge(0).all()


# ============================================================
# 7. Select relevant NYCHA address records
# ============================================================

nycha_matched = nycha[
    nycha["BIN"].isin(ll11["BIN"])
].copy()

nycha_matched = nycha_matched[
    [
        "BIN",
        "DEVELOPMENT",
        "BOROUGH",
        "BUILDING #",
        "ADDRESS",
        "LATITUDE",
        "LONGITUDE"
    ]
].copy()

print("\n7. Matched NYCHA address records")

print("Address records:", len(nycha_matched))
print("Unique buildings:", nycha_matched["BIN"].nunique())


# ============================================================
# 8. Check consistency within each NYCHA building
# ============================================================

consistency_columns = [
    "DEVELOPMENT",
    "BOROUGH",
    "BUILDING #"
]

consistency = nycha_matched.groupby("BIN")[
    consistency_columns
].nunique(dropna=False)

conflicts = consistency[
    (consistency > 1).any(axis=1)
]

print("\n8. Building information conflicts")
print(conflicts)

# Stop if the same BIN has inconsistent building information
assert conflicts.empty


# ============================================================
# 9. Aggregate NYCHA addresses by building
# ============================================================

nycha_buildings = nycha_matched.groupby("BIN").agg(
    development=("DEVELOPMENT", "first"),
    borough=("BOROUGH", "first"),
    building_number=("BUILDING #", "first"),
    addresses=(
        "ADDRESS",
        lambda x: "; ".join(sorted(x.dropna().unique()))
    ),
    address_count=("ADDRESS", "nunique"),
    nycha_latitude=("LATITUDE", "mean"),
    nycha_longitude=("LONGITUDE", "mean")
).reset_index()

assert nycha_buildings["BIN"].is_unique

print("\n9. Aggregated NYCHA buildings")

print("Number of buildings:", len(nycha_buildings))


# ============================================================
# 10. Construct permit-level dataset
# ============================================================

permit_data = ll11.merge(
    nycha_buildings,
    on="BIN",
    how="left",
    validate="many_to_one",
    indicator=True
)

# Check that all permits are matched successfully
assert permit_data["_merge"].eq("both").all()

permit_data = permit_data.drop(columns="_merge")

assert len(permit_data) == len(ll11)
assert permit_data["job_number"].is_unique

permit_data = permit_data.sort_values(
    ["development", "BIN", "job_number"]
).reset_index(drop=True)

print("\n10. Permit-level dataset")

print("Number of permits:", len(permit_data))
print("Number of buildings:", permit_data["BIN"].nunique())


# ============================================================
# 11. Construct alternative building-level dataset
# ============================================================

# Keep both sum and maximum reported lengths.
# Do not assume that different sheds are physically disjoint.

shed_buildings = permit_data.groupby("BIN").agg(
    permit_count=("job_number", "nunique"),
    shed_length_sum_ft=("shed_length_ft", "sum"),
    shed_length_max_ft=("shed_length_ft", "max"),
    age_max_days=("reported_age_days", "max"),
    age_min_days=("reported_age_days", "min"),
    first_permit_date=("first_permit_date", "min")
).reset_index()

building_data = shed_buildings.merge(
    nycha_buildings,
    on="BIN",
    how="inner",
    validate="one_to_one"
)

building_data = building_data.sort_values(
    ["development", "BIN"]
).reset_index(drop=True)

print("\n11. Building-level dataset")
print("Number of buildings:", len(building_data))

print("\nPermit count per building:")
print(building_data["permit_count"].value_counts())


# ============================================================
# 12. Final validation
# ============================================================

assert building_data["BIN"].is_unique

assert len(building_data) == permit_data["BIN"].nunique()

assert building_data["permit_count"].sum() == len(permit_data)

assert (
    building_data["shed_length_sum_ft"]
    >= building_data["shed_length_max_ft"]
).all()

print("\n12. Final validation")

print("Permit-level missing values:")
print(permit_data.isna().sum())

print("\nBuilding-level missing values:")
print(building_data.isna().sum())

print("\nPermit-level length and age statistics:")
print(
    permit_data[
        ["shed_length_ft", "reported_age_days"]
    ].describe()
)

print("\nBuilding-level length and age statistics:")
print(
    building_data[
        [
            "shed_length_sum_ft",
            "shed_length_max_ft",
            "age_max_days"
        ]
    ].describe()
)


# ============================================================
# 13. Export cleaned datasets
# ============================================================

permit_data.to_csv(
    "cleaned_ll11_permits.csv",
    index=False
)

building_data.to_csv(
    "cleaned_ll11_buildings.csv",
    index=False
)

print("\n13. Data cleaning completed")

print("Saved: cleaned_ll11_permits.csv")
print("Saved: cleaned_ll11_buildings.csv")
