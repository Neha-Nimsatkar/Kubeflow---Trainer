// Copyright The Kubeflow Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::config::config::CacheConfig;
use crate::head::provider::{DataFileTableProvider, empty_assignment, range_assignments};
use crate::head::writer::{DistributedWriterExec, ExecutorClient};
use arrow::array::UInt64Array;
use arrow::compute::concat_batches;
use arrow::record_batch::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::physical_expr::Partitioning;
use datafusion::physical_plan::execute_stream;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::prelude::SessionContext;
use datafusion::sql::TableReference;
use futures::StreamExt;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tracing::{error, info};

pub struct Distributor {
    ctx: Arc<SessionContext>,
    num_workers: usize,
    /// Iceberg source loaded at startup. `None` in push mode.
    data_file_provider: Option<Arc<DataFileTableProvider>>,
    mem_table_name: String,
    worker_map: Arc<HashMap<String, String>>,
    arrow_schema: SchemaRef,
    pub(crate) total_row_count: AtomicU64,
    /// Set once the dataset is complete. Pushes are rejected and reads allowed
    /// only after this is true.
    sealed: Arc<AtomicBool>,
    config: Arc<CacheConfig>,
}

impl Distributor {
    pub fn new(
        ctx: Arc<SessionContext>,
        num_workers: usize,
        data_file_provider: Option<Arc<DataFileTableProvider>>,
        mem_table_name: String,
        worker_map: Arc<HashMap<String, String>>,
        arrow_schema: SchemaRef,
        config: Arc<CacheConfig>,
    ) -> Self {
        Self {
            ctx,
            num_workers,
            data_file_provider,
            mem_table_name,
            worker_map,
            arrow_schema,
            total_row_count: AtomicU64::new(0),
            sealed: Arc::new(AtomicBool::new(false)),
            config,
        }
    }

    pub async fn init(&mut self) -> Result<()> {
        if self.data_file_provider.is_none() {
            // Push mode: register an empty layout so the head reports ready, and
            // wait for data through `ingest` followed by `seal`.
            let empty = RecordBatch::new_empty(self.arrow_schema.clone());
            let table = MemTable::try_new(self.arrow_schema.clone(), vec![vec![empty]])?;
            self.ctx
                .register_table(self.mem_table_name.clone(), Arc::new(table))?;
            info!("No METADATA_LOC set, head started empty and waits for pushed data");
            return Ok(());
        }
        let _ = self.load_data_file_locs().await?;
        let df = self
            .ctx
            .sql(&format!("select * from {}", self.mem_table_name))
            .await?
            .collect()
            .await?;
        let _ = arrow::util::pretty::print_batches(&df);

        let df = self
            .ctx
            .sql(&format!(
                "SELECT MAX(row_end_indexes) AS max FROM {}",
                self.mem_table_name
            ))
            .await?;
        let results = df.collect().await?;

        if let Some(batch) = results.first() {
            let column = batch.column(0);
            let max_value = column
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    DataFusionError::Execution("Failed to downcast to UInt64Array".to_string())
                })?
                .value(0);
            self.total_row_count.store(max_value + 1, Ordering::SeqCst);
            info!(
                "Total num of rows: {}",
                self.total_row_count.load(Ordering::SeqCst)
            );
        }

        self.distribute_data_files().await?;
        // An Iceberg-loaded dataset is complete as soon as it is distributed.
        self.sealed.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Whether the dataset is complete and can be read.
    pub fn is_sealed(&self) -> bool {
        self.sealed.load(Ordering::SeqCst)
    }

    /// Shared seal flag, exposed on the head's `/sealed` HTTP endpoint.
    pub fn sealed_flag(&self) -> Arc<AtomicBool> {
        self.sealed.clone()
    }

    /// Marks the pushed dataset complete. Fails if nothing was pushed, so an
    /// empty or failed push never lets the trainers start.
    pub fn seal(&self) -> Result<u64> {
        let total = self.total_row_count.load(Ordering::SeqCst);
        if total == 0 {
            return Err(DataFusionError::Execution(
                "cannot seal: no data has been pushed".to_string(),
            ));
        }
        self.sealed.store(true, Ordering::SeqCst);
        info!("Dataset sealed with {} rows", total);
        Ok(total)
    }

    pub async fn get_workers_to_connect(&self, start: u64, end: u64) -> Result<Vec<String>> {
        info!("start: {}, end: {}", start, end);
        let df = self.ctx.sql(format!("SELECT worker_ids FROM {} WHERE row_start_indexes <= {} AND row_end_indexes >= {}", self.mem_table_name, end, start).as_str()).await?;
        let results = df.collect().await?;
        let _ = arrow::util::pretty::print_batches(&results);

        let mut string_results: Vec<String> = Vec::new();

        for batch in results {
            for row in 0..batch.num_rows() {
                let mut row_string = String::new();
                let array = batch.column(0);
                let value = array
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| {
                        DataFusionError::Execution("Failed to downcast to UInt64Array".to_string())
                    })?
                    .value(row);
                let url = self.worker_map.get(&value.to_string()).ok_or_else(|| {
                    DataFusionError::Execution(format!("Worker {} not found in worker map", value))
                })?;
                row_string.push_str(url);
                string_results.push(row_string);
            }
        }
        Ok(string_results)
    }

    /// Accepts pushed rows: splits them across workers, sends each its chunk,
    /// then registers the layout table so training pods can find the data.
    pub async fn ingest(&self, batches: Vec<RecordBatch>) -> Result<()> {
        if self.is_sealed() {
            return Err(DataFusionError::Execution(
                "cache is sealed: the dataset can no longer be changed".to_string(),
            ));
        }
        let schema = batches
            .first()
            .ok_or_else(|| DataFusionError::Execution("no batches pushed".to_string()))?
            .schema();
        let all = concat_batches(&schema, &batches)?;
        let total = all.num_rows() as u64;
        if total == 0 {
            return Err(DataFusionError::Execution(
                "pushed data has no rows".to_string(),
            ));
        }

        let mut layout: Vec<(u64, u64, u64)> = Vec::new();
        for (worker_id, range) in split_ranges(total, self.num_workers)
            .into_iter()
            .enumerate()
        {
            let Some((start, end)) = range else { continue };
            let slice = all.slice(start as usize, (end - start + 1) as usize);
            let addr = self.worker_map.get(&worker_id.to_string()).ok_or_else(|| {
                DataFusionError::Execution(format!("Worker {} not found in worker map", worker_id))
            })?;
            let mut client = ExecutorClient::try_new(addr, self.config.connect_timeout).await?;
            client.send_data(slice, start).await?;
            layout.push((worker_id as u64, start, end));
        }

        let layout_batch = range_assignments(&layout)?;
        let table = MemTable::try_new(layout_batch.schema(), vec![vec![layout_batch]])?;

        // Replace the layout table that was built from Iceberg at startup.
        let _ = self.ctx.deregister_table(self.mem_table_name.as_str());
        self.ctx
            .register_table(self.mem_table_name.clone(), Arc::new(table))?;
        self.total_row_count.store(total, Ordering::SeqCst);
        info!("Ingested {} rows across {} workers", total, layout.len());
        Ok(())
    }

    async fn load_data_file_locs(&self) -> Result<()> {
        let provider = self
            .data_file_provider
            .clone()
            .ok_or_else(|| DataFusionError::Execution("no Iceberg table configured".to_string()))?;
        let memtable = MemTable::load(provider, Some(self.num_workers), &self.ctx.state())
            .await
            .map_err(|err: DataFusionError| {
                error!("Error loading table: {}", err);
                err
            })?;
        self.ctx
            .register_table(self.mem_table_name.clone(), Arc::new(memtable))
            .map_err(|err: DataFusionError| {
                error!("Failed to register table: {}", err);
                err
            })?;
        Ok(())
    }

    async fn distribute_data_files(&self) -> Result<()> {
        let table = self
            .ctx
            .table_provider(TableReference::parse_str(&self.mem_table_name))
            .await
            .map_err(|err: DataFusionError| {
                error!("Error retrieving table: {}", err);
                err
            })?;
        let plan = table.scan(&self.ctx.state(), None, &[], None).await?;
        let plan = RepartitionExec::try_new(plan, Partitioning::RoundRobinBatch(self.num_workers))?;
        let plan = DistributedWriterExec::new(
            Arc::new(plan),
            self.worker_map.clone(),
            self.arrow_schema.clone(),
            self.num_workers,
            self.config.clone(),
        );
        let _ = execute_stream(Arc::new(plan), self.ctx.task_ctx())?
            .collect::<Vec<_>>()
            .await;
        self.assign_empty_partitions().await?;
        Ok(())
    }

    /// Sends an empty assignment to every worker that was given no data files.
    ///
    /// `DistributedWriterExec` (via `send_record_batch`) routes each assignment by
    /// the `worker_ids` column of the batch that carries it, so a worker that holds
    /// no data files is never a destination. Such a worker never handles a `do_put`,
    /// never registers its memtable and therefore fails its readiness probe for the
    /// lifetime of the pod, which keeps the LeaderWorkerSet from ever becoming
    /// available. Telling it explicitly that it owns nothing lets it register an
    /// empty memtable and report ready.
    async fn assign_empty_partitions(&self) -> Result<()> {
        let batches = self
            .ctx
            .sql(&format!("SELECT worker_ids FROM {}", self.mem_table_name))
            .await?
            .collect()
            .await?;

        let mut assigned: HashSet<u64> = HashSet::new();
        for batch in &batches {
            let worker_ids = batch
                .column_by_name("worker_ids")
                .ok_or_else(|| {
                    DataFusionError::Execution("worker_ids column not found".to_string())
                })?
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    DataFusionError::Execution("Failed to downcast to UInt64Array".to_string())
                })?;
            assigned.extend(worker_ids.values().iter().copied());
        }

        for worker_id in 0..self.num_workers as u64 {
            if assigned.contains(&worker_id) {
                continue;
            }
            info!("Worker {worker_id} was assigned no data files, sending empty assignment");

            let addr = self.worker_map.get(&worker_id.to_string()).ok_or_else(|| {
                DataFusionError::Execution(format!("Worker {} not found in worker map", worker_id))
            })?;
            let batch = empty_assignment(worker_id, self.total_row_count.load(Ordering::SeqCst))?;
            let mut client = ExecutorClient::try_new(addr, self.config.connect_timeout).await?;
            client.send_batch(batch.schema(), vec![Ok(batch)]).await?;
        }
        Ok(())
    }
}

/// Splits `total` rows into one consecutive range per worker (inclusive ends).
/// Same rule as `get_partition_range`. Workers beyond the data get `None`.
pub(crate) fn split_ranges(total: u64, num_workers: usize) -> Vec<Option<(u64, u64)>> {
    let per = total.div_ceil(num_workers as u64);
    (0..num_workers as u64)
        .map(|w| {
            let start = w * per;
            if per == 0 || start >= total {
                None
            } else {
                Some((start, (start + per).min(total) - 1))
            }
        })
        .collect()
}

#[cfg(test)]
mod ingest_tests {
    use super::split_ranges;

    #[test]
    fn splits_rows_into_consecutive_ranges() {
        assert_eq!(
            split_ranges(10, 3),
            vec![Some((0, 3)), Some((4, 7)), Some((8, 9))]
        );
    }

    #[test]
    fn workers_without_rows_get_none() {
        assert_eq!(
            split_ranges(2, 4),
            vec![Some((0, 0)), Some((1, 1)), None, None]
        );
    }
}

#[cfg(test)]
mod seal_tests {
    use super::Distributor;
    use crate::config::config::{CacheConfig, DatasetConfig};
    use arrow::array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::SessionContext;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    fn push_mode_distributor() -> Distributor {
        let layout_schema = Arc::new(Schema::new(vec![
            Field::new("worker_ids", DataType::UInt64, false),
            Field::new("row_start_indexes", DataType::UInt64, false),
            Field::new("row_end_indexes", DataType::UInt64, false),
        ]));
        let config = Arc::new(CacheConfig {
            dataset: DatasetConfig {
                metadata_loc: None,
                schema_name: "default".to_string(),
                table_name: "reviews".to_string(),
            },
            connect_timeout: Duration::from_secs(1),
        });
        Distributor::new(
            Arc::new(SessionContext::new()),
            2,
            None,
            "memtable".to_string(),
            Arc::new(HashMap::new()),
            layout_schema,
            config,
        )
    }

    #[tokio::test]
    async fn push_mode_starts_empty_and_unsealed() {
        let mut distributor = push_mode_distributor();
        distributor.init().await.unwrap();
        assert!(!distributor.is_sealed());
        assert_eq!(distributor.total_row_count.load(Ordering::SeqCst), 0);
        let layout = distributor
            .ctx
            .sql("SELECT worker_ids FROM memtable")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(layout.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    }

    #[tokio::test]
    async fn seal_fails_without_pushed_data() {
        let mut distributor = push_mode_distributor();
        distributor.init().await.unwrap();
        assert!(distributor.seal().is_err());
        assert!(!distributor.is_sealed());
    }

    #[tokio::test]
    async fn seal_succeeds_after_data_and_blocks_further_pushes() {
        let mut distributor = push_mode_distributor();
        distributor.init().await.unwrap();
        // Simulate a completed ingest.
        distributor.total_row_count.store(10, Ordering::SeqCst);
        assert_eq!(distributor.seal().unwrap(), 10);
        assert!(distributor.sealed_flag().load(Ordering::SeqCst));

        let schema = Arc::new(Schema::new(vec![Field::new(
            "label",
            DataType::Int64,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1, 2]))]).unwrap();
        let err = distributor.ingest(vec![batch]).await.unwrap_err();
        assert!(err.to_string().contains("sealed"));
    }
}
