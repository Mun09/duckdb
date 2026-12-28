#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/planner/column_binding.hpp"

namespace duckdb {
class ClientContext;
class LogicalAggregate;
class LogicalOperator;

class MinMaxDynamicFilter {
public:
	explicit MinMaxDynamicFilter(ClientContext &context);

	void Optimize(LogicalOperator &op);

private:
	void VisitOperator(LogicalOperator &op, bool cte_contains_dml);
	void TryOptimizeAggregate(LogicalAggregate &op, bool cte_contains_dml);
	void TrySetScanOrder(LogicalAggregate &op, ColumnBinding binding, bool is_min);

private:
	ClientContext &context;
};

} // namespace duckdb
