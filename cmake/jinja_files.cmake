# The Jinja engine's files (path | SHA-256 | destination under third_party/ | llama.cpp release), fetched by
# mako-common's cmake/llama_cpp_sources.cmake. Pinned apart from the GEMV kernels' release: b13370 parses argument
# unpacking (`f(**kw)`) and chained comparisons, which DeepSeek-V4.1-Flash-1214's template uses.
set(MAKO_LLAMA_JINJA_RELEASE b13370)
set(MAKO_LLAMA_CPP_EXTRA_FILES
    "common/jinja/lexer.h|c6eac8d9adbcdf0b3bdecc4789a1eadd1c66ec1832fa77e87d430cb45f0d65f5|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/lexer.cpp|9cb9d3fe394541a8fca6cd752cbb701dc21497a1b933e6e956d4271af0f73fe8|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/parser.h|6225eb759da910f3dd7753aed71c6938131cfa04c609d744e6f1390396422316|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/parser.cpp|a8776d8c628cdc70a81f7a3420926536669bbd76d0c7c717985f36534bc7c7da|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/runtime.h|3bbcbd506c9b6efc373ded10942cfce538df25f9d02fb91a8acc952b8f63cf65|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/runtime.cpp|0bd758ec80312805b43c50765b51806fa5a9cf06b76a7ab94e29b227c0544546|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/string.h|9d2cd7d287fdb0246d4762c82a0ae7fe348d22de931ba0946cc6a3e0f0c060a3|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/string.cpp|49dbf835b4c1c12d2742771d98cd0979712a3f77ff80e128457bb36cac007328|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/value.h|1d414d134ad97fd932476b6b07b09f9dc88c4c9fe7039c07d761320ff245c437|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/value.cpp|c2192ecf661cd3ad819d0581f53866fd08874dce318ae7f17c47ec5c35f78973|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/jinja/utils.h|a2172202e7378487c6b7eb44700cbcf0cb2e8bdf84f621f364a5272a0238a98d|jinja/jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/unicode.h|219b9257ac567a3e6bcf0f552c9a9ddc01d46a15eb4d2829ae5e069e643f0ec5|jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "common/unicode.cpp|191c00abab788e59e83e29fb877047fcbac1f4d6088c5e9962d38ac2e694686c|jinja|${MAKO_LLAMA_JINJA_RELEASE}"
    "LICENSE|94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d|jinja|${MAKO_LLAMA_JINJA_RELEASE}")
