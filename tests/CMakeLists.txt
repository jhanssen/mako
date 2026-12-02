add_executable(gemv_test gemv_test.cpp)
target_link_libraries(gemv_test PRIVATE mako_glm)

add_executable(tokenizer_test tokenizer_test.cpp)
target_link_libraries(tokenizer_test PRIVATE mako_text mako_stream)

add_executable(chat_test chat_test.cpp)
target_link_libraries(chat_test PRIVATE mako_chat mako_text)

add_executable(server_test server_test.cpp)
target_link_libraries(server_test PRIVATE mako_server glaze_headers)

add_executable(server_http_test server_http_test.cpp)
target_link_libraries(server_http_test PRIVATE mako_server httplib_headers)

add_executable(server_cancel_test server_cancel_test.cpp)
target_link_libraries(server_cancel_test PRIVATE mako_server httplib_headers glaze_headers)

add_executable(template_cases_test template_cases_test.cpp)
target_link_libraries(template_cases_test PRIVATE mako_chat mako_gguf)

add_executable(ds_topk_test ds_topk_test.cpp)
target_link_libraries(ds_topk_test PRIVATE mako_dsv41)
add_executable(ds_idx_score_test ds_idx_score_test.cpp)
target_link_libraries(ds_idx_score_test PRIVATE mako_dsv41)

add_executable(dsv41_test dsv41_test.cpp)
target_link_libraries(dsv41_test PRIVATE mako_dsv41)

add_executable(engram_test engram_test.cpp)
target_link_libraries(engram_test PRIVATE mako_dsv41)

add_executable(template_test template_test.cpp)
target_link_libraries(template_test PRIVATE mako_chat)

add_executable(sampler_test sampler_test.cpp)
target_link_libraries(sampler_test PRIVATE mako_gen)

add_executable(loop_guard_test loop_guard_test.cpp)
target_link_libraries(loop_guard_test PRIVATE mako_gen)

add_executable(lookup_test lookup_test.cpp)
target_link_libraries(lookup_test PRIVATE mako_gen)

add_executable(vision_prep_test vision_prep_test.cpp)
target_link_libraries(vision_prep_test PRIVATE mako_vision)

add_executable(gemm_test gemm_test.cpp)
target_link_libraries(gemm_test PRIVATE mako_mtl)

add_executable(reload_test reload_test.cpp)
target_link_libraries(reload_test PRIVATE mako_glm mako_dsv41 mako_gen)
target_compile_definitions(reload_test PRIVATE MAKO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_executable(regress_test regress_test.cpp)
target_link_libraries(regress_test PRIVATE mako_glm mako_text)
target_compile_definitions(regress_test PRIVATE MAKO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data"
                                                MAKO_CALIBRATION="${CMAKE_SOURCE_DIR}/data/calibration.txt")

# ctest -L <label> (ctest --print-labels); a test whose model is not configured exits 77 (skipped).
add_test(NAME tokenizer COMMAND tokenizer_test "${MAKO_MODEL}" ${CMAKE_CURRENT_SOURCE_DIR}/data/glm_tokenizer_cases.bin
                                ${CMAKE_CURRENT_SOURCE_DIR}/data/glm_tokenizer_expected.txt)
# DeepSeek-V4.1's tokenizer on the same cases (expected ids from the reference tokenizer).
add_test(NAME tokenizer_ds41 COMMAND tokenizer_test "${MAKO_DS41_MODEL}" ${CMAKE_CURRENT_SOURCE_DIR}/data/glm_tokenizer_cases.bin
                                     ${CMAKE_CURRENT_SOURCE_DIR}/data/ds41_tokenizer_expected.txt)
add_test(NAME template_ds41 COMMAND template_cases_test "${MAKO_DS41_MODEL}" ${CMAKE_CURRENT_SOURCE_DIR}/data/ds41_template)
# The Engram tables: MAKO_DS41_ENGRAM, else the model's own shards.
if(MAKO_DS41_ENGRAM)
    set(DS41_ENGRAM "${MAKO_DS41_ENGRAM}")
else()
    set(DS41_ENGRAM "${MAKO_DS41_MODEL}")
endif()
# DeepSeek-V4.1 engine checks (ablation sites and invariants; MAKO_DS41_ABLATION adds a real file's prefill check).
add_test(NAME dsv41 COMMAND dsv41_test "${MAKO_DS41_MODEL}" "${DS41_ENGRAM}" ${MAKO_DS41_ABLATION})
set_tests_properties(dsv41 PROPERTIES LABELS e2e RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
# Engram hashing and row decoding (expected rows from the reference hasher, values decoded independently).
add_test(NAME engram_ds41 COMMAND engram_test "${MAKO_DS41_MODEL}" "${DS41_ENGRAM}"
                                  ${CMAKE_CURRENT_SOURCE_DIR}/data/ds41_engram_expected.txt)
add_test(NAME gemv COMMAND gemv_test "${MAKO_MODEL}")
add_test(NAME gemm COMMAND gemm_test "${MAKO_MODEL}")
add_test(NAME gemm_synthetic COMMAND gemm_test --synthetic)
add_test(NAME ds_topk COMMAND ds_topk_test)
add_test(NAME ds_idx_score COMMAND ds_idx_score_test)
set_tests_properties(ds_topk ds_idx_score PROPERTIES LABELS kernels)
set_tests_properties(gemm_synthetic PROPERTIES LABELS kernels RESOURCE_LOCK gpu_model)
# DeepSeek-V4.1's expert formats (IQ3_S down projections, IQ2_S gate) against the GEMV.
add_test(NAME gemm_ds41 COMMAND gemm_test "${MAKO_DS41_MODEL}" blk.0.ffn_down_exps.weight blk.0.ffn_gate_exps.weight)
# Hy4-flash's IQ3_XXS experts, the fused gate-up-SwiGLU GEMM among them.
add_test(NAME gemm_hy4f COMMAND gemm_test "${MAKO_HY4F_MODEL}" blk.5.ffn_gate_exps.weight blk.5.ffn_down_exps.weight)
foreach(c decode prefill parity spec session pool ablate long)
    add_test(NAME e2e_${c} COMMAND regress_test "${MAKO_MODEL}" ${c})
    set_tests_properties(e2e_${c} PROPERTIES LABELS e2e RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
endforeach()
set_tests_properties(e2e_decode e2e_prefill e2e_parity e2e_spec PROPERTIES LABELS "e2e;quick")
# Conversations across the engine destroyed and built again.
add_test(NAME e2e_reload COMMAND reload_test "${MAKO_MODEL}")
set_tests_properties(e2e_reload PROPERTIES LABELS e2e RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
add_test(NAME ds41_reload COMMAND reload_test "${MAKO_DS41_MODEL}" "${DS41_ENGRAM}")
set_tests_properties(ds41_reload PROPERTIES LABELS e2e RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
add_test(NAME sampler COMMAND sampler_test)
add_test(NAME loop_guard COMMAND loop_guard_test)
add_test(NAME lookup COMMAND lookup_test)
add_test(NAME template COMMAND template_test)
add_test(NAME vision_prep COMMAND vision_prep_test ${CMAKE_CURRENT_SOURCE_DIR}/data/vision)
add_test(NAME server COMMAND server_test "${MAKO_MODEL}")
add_test(NAME server_checks COMMAND server_test --no-model)
add_test(NAME server_ds41 COMMAND server_test "${MAKO_DS41_MODEL}")
add_test(NAME server_http COMMAND server_http_test "${MAKO_MODEL}")
add_test(NAME server_cancel COMMAND server_cancel_test "${MAKO_MODEL}")
add_test(NAME server_cancel_hy4f COMMAND server_cancel_test "${MAKO_HY4F_MODEL}")
add_test(NAME chat COMMAND chat_test "${MAKO_MODEL}" ${CMAKE_CURRENT_SOURCE_DIR}/data/glm_chat_cases.bin)
set_tests_properties(tokenizer tokenizer_ds41 template_ds41 chat PROPERTIES LABELS tokenizer)
set_tests_properties(engram_ds41 PROPERTIES LABELS dsv41)
set_tests_properties(server server_ds41 server_http server_cancel server_cancel_hy4f PROPERTIES LABELS server)
# cpu: no GPU and no model (what CI runs on GitHub's macOS runners, which have no usable Metal device).
set_tests_properties(sampler PROPERTIES LABELS "sampler;cpu")
set_tests_properties(loop_guard PROPERTIES LABELS "sampler;cpu")
set_tests_properties(lookup PROPERTIES LABELS "sampler;cpu")
set_tests_properties(template PROPERTIES LABELS "tokenizer;cpu")
set_tests_properties(vision_prep PROPERTIES LABELS "vision;cpu")
set_tests_properties(server_checks PROPERTIES LABELS "server;cpu")
add_executable(arena_budget_test arena_budget_test.cpp)
target_link_libraries(arena_budget_test PRIVATE mako_core)
add_test(NAME arena_budget COMMAND arena_budget_test)
set_tests_properties(arena_budget PROPERTIES LABELS cpu)
# Lending the LLM's memory to another process (a stand-in LLM; no GPU or model).
add_executable(session_respell_test session_respell_test.cpp)
target_link_libraries(session_respell_test PRIVATE mako_gen)
add_test(NAME session_respell COMMAND session_respell_test)
set_tests_properties(session_respell PROPERTIES LABELS cpu)
add_executable(models_test models_test.cpp)
target_link_libraries(models_test PRIVATE mako_server httplib_headers)
add_test(NAME models COMMAND models_test)
set_tests_properties(models PROPERTIES LABELS "server;cpu")
set_tests_properties(gemv gemm gemm_ds41 gemm_hy4f PROPERTIES LABELS kernels RESOURCE_LOCK gpu_model)
set_tests_properties(tokenizer tokenizer_ds41 template_ds41 engram_ds41 gemm_ds41 gemm_hy4f chat server server_ds41 server_http server_cancel server_cancel_hy4f gemv gemm PROPERTIES SKIP_RETURN_CODE 77)




add_executable(engram_decode_test engram_decode_test.cpp)
target_link_libraries(engram_decode_test PRIVATE mako_mtl mako_gguf)
add_test(NAME engram_decode COMMAND engram_decode_test)
set_tests_properties(engram_decode PROPERTIES LABELS kernels)
add_executable(hc_test hc_test.cpp)
target_link_libraries(hc_test PRIVATE mako_mtl)
add_test(NAME hc COMMAND hc_test)
set_tests_properties(hc PROPERTIES LABELS kernels)
# The threadgroup-size guard: the 1024-thread kernels fit on this GPU, and a dispatch past a pipeline's limit is refused.
add_executable(tg_limit_test tg_limit_test.cpp)
target_link_libraries(tg_limit_test PRIVATE mako_gpu)
add_test(NAME tg_limit COMMAND tg_limit_test)
set_tests_properties(tg_limit PROPERTIES LABELS kernels)

# DeepSeek-V4.1 against the reference engine's logits (tests/data/ds41_*): short prose (prefill alone is the quick
# check), a 24K-token prompt's tail, the miss penalty, dense Q6_K, and the drafter (MAKO_DS41_DSPARK); long_noskip (the
# prefill with every row through every layer, not the default) is labelled slow only.
add_executable(ds41_ref_test ds41_ref_test.cpp)
target_link_libraries(ds41_ref_test PRIVATE mako_dsv41 mako_gen)
target_compile_definitions(ds41_ref_test PRIVATE MAKO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
foreach(m prefill short long long_noskip penalty q6k dspark lookup pool)
    add_test(NAME ds41_${m} COMMAND ds41_ref_test "${MAKO_DS41_MODEL}" "${DS41_ENGRAM}" ${m} "${MAKO_DS41_DSPARK}")
    set_tests_properties(ds41_${m} PROPERTIES LABELS e2e RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
endforeach()
set_tests_properties(ds41_prefill PROPERTIES LABELS "e2e;quick")
set_tests_properties(ds41_long_noskip PROPERTIES LABELS slow)

add_executable(hy4f_positions_test hy4f_positions_test.cpp)
target_link_libraries(hy4f_positions_test PRIVATE mako_hy4f)
add_test(NAME hy4f_positions COMMAND hy4f_positions_test)
set_tests_properties(hy4f_positions PROPERTIES LABELS "hy4f;cpu")
add_executable(hy4f_config_test hy4f_config_test.cpp)
target_link_libraries(hy4f_config_test PRIVATE mako_hy4f)
add_test(NAME hy4f_config COMMAND hy4f_config_test "${MAKO_HY4F_MODEL}")
set_tests_properties(hy4f_config PROPERTIES LABELS hy4f SKIP_RETURN_CODE 77)
add_test(NAME tokenizer_hy4f COMMAND tokenizer_test "${MAKO_HY4F_MODEL}" ${CMAKE_CURRENT_SOURCE_DIR}/data/glm_tokenizer_cases.bin
         ${CMAKE_CURRENT_SOURCE_DIR}/data/hy4f_tokenizer_expected.txt)
add_test(NAME tokenizer_hy4f_special COMMAND tokenizer_test "${MAKO_HY4F_MODEL}" ${CMAKE_CURRENT_SOURCE_DIR}/data/hy4f_tokenizer_cases.bin
         ${CMAKE_CURRENT_SOURCE_DIR}/data/hy4f_special_expected.txt)
set_tests_properties(tokenizer_hy4f tokenizer_hy4f_special PROPERTIES LABELS "tokenizer;hy4f" SKIP_RETURN_CODE 77)
add_executable(vision_hy4f_test vision_hy4f_test.cpp)
target_link_libraries(vision_hy4f_test PRIVATE mako_vision)
add_test(NAME vision_hy4f COMMAND vision_hy4f_test "${MAKO_HY4F_MMPROJ}" ${CMAKE_CURRENT_SOURCE_DIR}/data/vision)
set_tests_properties(vision_hy4f PROPERTIES LABELS "hy4f;vision" RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
add_executable(hy4f_ablation_test hy4f_ablation_test.cpp)
target_link_libraries(hy4f_ablation_test PRIVATE mako_hy4f)
add_test(NAME hy4f_ablation COMMAND hy4f_ablation_test "${MAKO_HY4F_MODEL}" "${MAKO_HY4F_ABLATION}")
set_tests_properties(hy4f_ablation PROPERTIES LABELS hy4f RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
add_executable(hy4f_spec_test hy4f_spec_test.cpp)
target_link_libraries(hy4f_spec_test PRIVATE mako_hy4f)
target_compile_definitions(hy4f_spec_test PRIVATE MAKO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_test(NAME hy4f_spec COMMAND hy4f_spec_test "${MAKO_HY4F_MODEL}" "${MAKO_HY4F_DFLY2}")
set_tests_properties(hy4f_spec PROPERTIES LABELS hy4f RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
add_executable(hy4f_ref_test hy4f_ref_test.cpp)
target_link_libraries(hy4f_ref_test PRIVATE mako_hy4f mako_vision mako_text mako_chat)
target_compile_definitions(hy4f_ref_test PRIVATE MAKO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_test(NAME hy4f_ref COMMAND hy4f_ref_test "${MAKO_HY4F_MODEL}" "${MAKO_HY4F_MMPROJ}")
set_tests_properties(hy4f_ref PROPERTIES LABELS "hy4f;e2e" RESOURCE_LOCK gpu_model SKIP_RETURN_CODE 77)
