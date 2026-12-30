#ifndef CRAFTZERO_H
#define CRAFTZERO_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* ABI v3, x64, C calling convention, default alignment. Boolean fields are 0/1.
 * v2 adds cz_create_json and cz_info_json, v3 adds cz_reset and cz_trace.
 * The v1 structs and functions are unchanged. */
typedef struct CzHandle CzHandle;
typedef struct CzRecipe {
    uint32_t recipe_id;
    int32_t recipe_level;
    uint32_t conditions_flag;
    int32_t max_progress;
    int32_t max_quality;
    int32_t max_durability;
    int32_t progress_divider;
    int32_t progress_modifier;
    int32_t quality_divider;
    int32_t quality_modifier;
    uint8_t job_level;
    uint8_t is_expert;
    uint8_t is_cosmic;
    uint8_t stellar_steady_hand_charges;
} CzRecipe;

typedef struct CzStats {
    int32_t craftsmanship;
    int32_t control;
    int32_t max_cp;
    uint8_t level;
    uint8_t manipulation;
    uint8_t splendorous_buff;
    uint8_t specialist;
} CzStats;

typedef struct CzState {
    int32_t step;
    int32_t progress;
    int32_t quality;
    int32_t durability;
    int32_t cp;
    uint32_t material_miracle_remaining_us;
    uint8_t condition;
    uint8_t inner_quiet;
    uint8_t muscle_memory;
    uint8_t waste_not;
    uint8_t veneration;
    uint8_t innovation;
    uint8_t great_strides;
    uint8_t manipulation;
    uint8_t final_appraisal;
    uint8_t stellar_steady_hand;
    uint8_t trained_perfection_active;
    uint8_t trained_perfection_used;
    uint8_t heart_and_soul_active;
    uint8_t heart_and_soul_used;
    uint8_t quick_innovation_used;
    uint8_t careful_obs_used;
    uint8_t stellar_steady_hand_charges;
    uint8_t expedience_active;
    uint8_t combo;
    uint8_t material_miracle_available;
} CzState;

typedef struct CzRequest {
    uint64_t craft_id;
    CzRecipe recipe;
    CzStats stats;
    CzState state;
    int32_t starting_quality;
    int32_t target_quality;
    uint32_t sims;
    int32_t observed_action;
    uint32_t source;
} CzRequest;

typedef struct CzAdvice {
    double elapsed_ms;
    int32_t action;
    uint32_t sims_executed;
    uint8_t terminal;
    uint8_t can_finish;
    uint8_t cache_hit;
    uint8_t reserved[5];
} CzAdvice;

/* Recipe level is the resolved RecipeLevelTable row ID. Recipe ID 0 = unknown.
 * source: 0 live, 1 preview, 2 prediction. Use the same craft_id for consecutive steps.
 * target_quality -1 = maximum, observed_action -1 = none, sims 0 = 512.
 * Returned action -1 = no recommendation. Check terminal and can_finish.
 *
 * All char* results are NULL on success or an owned error message. Read output
 * only on success. Free errors AND JSON results with cz_string_free. All paths
 * and JSON strings are NUL-terminated UTF-8. Input buffers are borrowed.
 * Use NULL for no catalog/cache. Catalog loading requires the catalog feature.
 * Keep the library loaded for process lifetime (background solver workers).
 *
 * cz_create_json takes a JSON object. Only "model" is required:
 *   {"model": "model.safetensors", "catalog": null, "cache_dir": null,
 *    "cache_max_mb": 2048, "threads": 1, "sims": 512, "table_free": <build preset>,
 *    "table_free_nodes": 200000, "confident_budget": null, "low_value_threshold": null,
 *    "uncertain_escape": false, "reuse_counts_toward_budget": false}
 * Unknown keys are errors. cz_create(model, catalog, cache_dir, threads) equals
 * cz_create_json with those four keys. cz_info_json reports the model, the
 * resolved options and "status" ("ok", or "recovering" after a worker panic).
 */
uint32_t cz_abi_version(void);
char *cz_create(const char *model, const char *catalog, const char *cache_dir,
                uint32_t threads, CzHandle **out);
char *cz_create_json(const char *options, CzHandle **out);
char *cz_info_json(const CzHandle *handle, char **out);
char *cz_advise(const CzHandle *handle, const CzRequest *request, CzAdvice *out);
char *cz_advise_json(const CzHandle *handle, const char *request, char **out);
char *cz_lookup_json(const CzHandle *handle, const char *query, char **out);
/* Drop all search trees, prepared scenarios and background probes and reseed the RNG.
 * The handle then answers like a newly created one without reloading the model. */
char *cz_reset(const CzHandle *handle);
/* Trace every later cz_advise_json call to JSON Lines in dir, one file per craft_id named
 * <UTC yyyyMMdd-HHmmss-fff>Z-<recipe_id>.jsonl. A new craft_id resets the handle first and deletes
 * the oldest .jsonl files in dir beyond keep (0 = 50, at most 1000). client names the host in
 * each file. A null dir stops tracing. See docs/native-inference.md for the line format. */
char *cz_trace(const CzHandle *handle, const char *dir, uint32_t keep, const char *client);
void cz_string_free(char *text);
/* Destroy each handle once after all calls have returned. */
void cz_destroy(CzHandle *handle);

#ifdef __cplusplus
}
#endif
#endif
