const num = (v, d = 0) => (Number.isFinite(Number(v)) ? Number(v) : d);
const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
const kbToGB = (kb) => kb / 1024 / 1024;
const kbToTB = (kb) => kbToGB(kb) / 1024;

const DEFAULTS = {
	pricing: {
		titanPer1k: 0.00002, // Titan Embeddings v2 (US$ / 1k tokens)
		s3vStoragePerGbMonth: 0.06, // S3 Vectors storage (US$ / GB·mês)
		s3vPutPerGb: 0.2, // S3 Vectors PUT (US$ / GB, one-time)
		s3vApiPerMillion: 2.5, // S3 Vectors API (US$ / 1.000.000 consultas)
		s3vTier1PerTb: 0.004, // Dados processados (US$ / TB, até 100k vetores)
		s3vTier2PerTb: 0.002, // Dados processados (US$ / TB, acima de 100k vetores)
		novaLiteInputPer1k: 0.00006, // Amazon Nova Lite input (US$ / 1k tokens)
		novaLiteOutputPer1k: 0.00024, // Amazon Nova Lite output (US$ / 1k tokens)
		dataAutomationPerPage: 0.01, // Opcional (US$ / página)
	},
	corpus: {
		corpusTokens: 5_000_000,
		chunkTokens: 800,
		overlapTokens: 200,
		dims: 1024,
		bytesPerDim: 4, // float32
		filterableMetaKB: 1.0,
		nonFilterableMetaKB: 1.0,
		keyKB: 0.17,
	},
	query: {
		// POR CONTA
		queriesPerMonth: 200, // << número realista por conta
		questionTokens: 80,
		systemTokens: 150,
		contextChunks: 5,
		contextTokensPerChunk: 400,
		outputTokens: 500,

		// estimativa de varredura
		scanFraction: 1.0, // fração do índice varrida por consulta (0..1)
		overrideVectorsProcessed: '', // se preencher, usa este valor em vez da fração

		// escopo do cálculo
		scope: 'per_account', // "per_account" (padrão) | "aggregate"
		accountsCount: 1, // usado quando scope = "aggregate"
	},
	fx: {
		useFx: false,
		usdToBrl: 5.5,
	},
	extras: {
		useDataAutomation: false,
		pages: 0,
	},
};

function mergeDefaults(defaults, input = {}) {
	const out = JSON.parse(JSON.stringify(defaults));
	for (const k of Object.keys(input || {})) {
		if (input[k] && typeof input[k] === 'object' && !Array.isArray(input[k])) {
			out[k] = Object.assign({}, out[k] || {}, input[k]);
		} else {
			out[k] = input[k];
		}
	}
	return out;
}

/**
 * Calcula custos da KB (S3 Vectors + Embeddings + LLM).
 * Por padrão calcula POR CONTA; pode somar várias contas (agregado).
 * @param {Object} input - sobrescreva partes de DEFAULTS conforme necessário
 * @returns {Object} resultados detalhados (USD + opcional BRL)
 */
function calculateKbCost(input = {}) {
	const state = mergeDefaults(DEFAULTS, input);
	const { pricing, corpus, query, fx, extras } = state;

	const chunk = Math.max(1, num(corpus.chunkTokens, 800));
	const overlap = clamp(num(corpus.overlapTokens, 0), 0, chunk - 1);
	const step = Math.max(1, chunk - overlap);

	const corpusTokens = Math.max(0, num(corpus.corpusTokens, 0));

	// Vetores e tokens de embedding (duplicação por overlap)
	const vectors = Math.ceil(corpusTokens / step);
	const duplicationFactor = chunk / step; // >= 1
	const embeddingTokens = Math.round(corpusTokens * duplicationFactor);

	// Tamanho de vetor (KB)
	const vectorDataKB = (num(corpus.dims, 1024) * num(corpus.bytesPerDim, 4)) / 1024; // bytes->KB
	const QUERY_AVG_KB = vectorDataKB + num(corpus.filterableMetaKB, 1) + num(corpus.keyKB, 0.17);
	const STORAGE_AVG_KB = QUERY_AVG_KB + num(corpus.nonFilterableMetaKB, 1);

	// Storage & PUT
	const storageKB = vectors * STORAGE_AVG_KB;
	const storageGB = kbToGB(storageKB);

	// One-time
	const embeddingsUSD = (embeddingTokens / 1000) * num(pricing.titanPer1k);
	const putUSD = storageGB * num(pricing.s3vPutPerGb);
	const dataAutomationUSD = extras.useDataAutomation ? num(extras.pages, 0) * num(pricing.dataAutomationPerPage) : 0;
	const oneTimeUSD = embeddingsUSD + putUSD + dataAutomationUSD;

	// Mensal (storage)
	const storageMonthlyUSD = storageGB * num(pricing.s3vStoragePerGbMonth);

	// Retrieval por consulta (S3 Vectors)
	const apiPerQuery = num(pricing.s3vApiPerMillion) / 1_000_000;
	let processedVectors = vectors * clamp(num(query.scanFraction, 1), 0, 1);
	const override = String(query.overrideVectorsProcessed || '').trim();
	if (override.length > 0) {
		const ov = Math.max(0, Math.floor(num(override)));
		if (ov > 0) processedVectors = Math.min(vectors, ov);
	}

	const tier1Vecs = Math.min(processedVectors, 100_000);
	const tier2Vecs = Math.max(0, processedVectors - 100_000);
	const tier1TB = kbToTB(tier1Vecs * QUERY_AVG_KB);
	const tier2TB = kbToTB(tier2Vecs * QUERY_AVG_KB);
	const dataCost = tier1TB * num(pricing.s3vTier1PerTb) + tier2TB * num(pricing.s3vTier2PerTb);
	const retrievalPerQueryUSD = apiPerQuery + dataCost;

	// LLM por consulta
	const inputTokens =
		Math.max(0, num(query.questionTokens)) +
		Math.max(0, num(query.systemTokens)) +
		Math.max(0, num(query.contextChunks)) * Math.max(0, num(query.contextTokensPerChunk));
	const outputTokens = Math.max(0, num(query.outputTokens));
	const llmPerQueryUSD = (inputTokens / 1000) * num(pricing.novaLiteInputPer1k) + (outputTokens / 1000) * num(pricing.novaLiteOutputPer1k);

	const perQueryUSD = retrievalPerQueryUSD + llmPerQueryUSD;

	// POR CONTA (padrão)
	const monthlyQueriesUSD = perQueryUSD * Math.max(0, num(query.queriesPerMonth));
	const monthlyRecurringUSD = monthlyQueriesUSD + storageMonthlyUSD;

	// AGREGADO (várias contas) — opcional
	const accountsCount = Math.max(1, Math.floor(num(query.accountsCount, 1)));
	const isAggregate = String(query.scope) === 'aggregate';
	const monthlyQueriesUSD_total = isAggregate ? monthlyQueriesUSD * accountsCount : monthlyQueriesUSD;
	const monthlyRecurringUSD_total = isAggregate ? monthlyRecurringUSD * accountsCount : monthlyRecurringUSD;

	const toBRL = (usd) => (fx.useFx ? usd * num(fx.usdToBrl, 5.5) : usd);

	return {
		// sizing
		vectors,
		embeddingTokens,
		vectorDataKB,
		QUERY_AVG_KB,
		STORAGE_AVG_KB,
		storageGB,
		processedVectors,
		// costs
		embeddingsUSD,
		putUSD,
		dataAutomationUSD,
		oneTimeUSD,
		storageMonthlyUSD,
		retrievalPerQueryUSD,
		llmPerQueryUSD,
		perQueryUSD,
		monthlyQueriesUSD,
		monthlyRecurringUSD,
		// agregado
		accountsCount,
		isAggregate,
		monthlyQueriesUSD_total,
		monthlyRecurringUSD_total,
		// BRL
		BRL: {
			oneTime: toBRL(oneTimeUSD),
			storageMonthly: toBRL(storageMonthlyUSD),
			retrievalPerQuery: toBRL(retrievalPerQueryUSD),
			llmPerQuery: toBRL(llmPerQueryUSD),
			perQuery: toBRL(perQueryUSD),
			monthlyQueries: toBRL(monthlyQueriesUSD),
			monthlyRecurring: toBRL(monthlyRecurringUSD),
			monthlyQueries_total: toBRL(monthlyQueriesUSD_total),
			monthlyRecurring_total: toBRL(monthlyRecurringUSD_total),
		},
		inputs: state,
	};
}

function printSummary(nome, r) {
	console.log(`\n=== ${nome} (por conta) ===`);
	console.log(`Preparação única:  US$ ${r.oneTimeUSD.toFixed(2)}`);
	console.log(`Armazenamento/mês: US$ ${r.storageMonthlyUSD.toFixed(2)}`);
	console.log(`Por pergunta:      US$ ${r.perQueryUSD.toFixed(4)} (busca + modelo)`);
	console.log(`Mensal estimado:   US$ ${r.monthlyRecurringUSD.toFixed(2)}`);
}

// ---- 1) USO LEVE — ~50 perguntas/mês por CONTA
const leve = calculateKbCost({
	query: {
		queriesPerMonth: 50, // por conta
	},
	corpus: {
		corpusTokens: 1_000_000,
	},
});
printSummary('Uso leve', leve);

// ---- 2) USO MODERADO — ~200 perguntas/mês por CONTA
const moderado = calculateKbCost({
	query: {
		queriesPerMonth: 200, // por conta
	},
	corpus: {
		corpusTokens: 5_000_000,
	},
});
printSummary('Uso moderado', moderado);

// ---- 3) USO GRANDE — ~800 perguntas/mês por CONTA
const grande = calculateKbCost({
	query: {
		queriesPerMonth: 800, // por conta (alto, mas plausível)
	},
	corpus: {
		corpusTokens: 10_000_000, // pode ajustar conforme cada conta
	},
});
printSummary('Uso grande', grande);
