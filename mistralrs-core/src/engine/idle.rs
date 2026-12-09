use std::{
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use tokio::sync::mpsc::{Receiver, Sender};

use crate::Request;

const ENGINE_REQUEST_SENDERS: usize = 2;

#[derive(Default)]
pub(crate) struct EngineIdle {
    state: Mutex<IdleState>,
}

#[derive(Default)]
struct IdleState {
    parked_since: Option<Instant>,
    agentic_runs: usize,
}

impl EngineIdle {
    pub(super) fn park(&self, now: Instant) {
        self.state.lock().unwrap().parked_since = Some(now);
    }

    pub(super) fn resume(&self) {
        self.state.lock().unwrap().parked_since = None;
    }

    pub(super) fn poll_recv(
        &self,
        receiver: &mut Receiver<Request>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Request>> {
        // Dequeue and clear the idle timestamp together so eviction cannot miss a request.
        let mut state = self.state.lock().unwrap();
        let request = receiver.poll_recv(cx);
        if request.is_ready() {
            state.parked_since = None;
        }
        request
    }

    pub(crate) fn can_unload(&self, sender: &Sender<Request>, timeout: Duration) -> bool {
        let state = self.state.lock().unwrap();
        state.agentic_runs == 0
            && state.parked_since.is_some_and(|since| since.elapsed() >= timeout)
            && !sender.is_closed()
            && sender.weak_count() == 0
            // The registry write lock prevents new callers from cloning a sender.
            && sender.strong_count() == ENGINE_REQUEST_SENDERS
            && sender.capacity() == sender.max_capacity()
    }

    pub(super) fn start_agentic_run(self: &Arc<Self>) -> AgenticRun {
        self.state.lock().unwrap().agentic_runs += 1;
        AgenticRun(self.clone())
    }
}

pub(super) struct AgenticRun(Arc<EngineIdle>);

impl Drop for AgenticRun {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        state.agentic_runs -= 1;
        if state.agentic_runs == 0 && state.parked_since.is_some() {
            state.parked_since = Some(Instant::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMEOUT: Duration = Duration::from_secs(60);

    #[test]
    fn only_an_idle_engine_with_no_ingress_can_be_unloaded() {
        let idle = EngineIdle::default();
        let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
        let _engine_sender = sender.clone();
        assert!(!idle.can_unload(&sender, TIMEOUT));

        idle.park(Instant::now() - TIMEOUT);
        assert!(idle.can_unload(&sender, TIMEOUT));

        let weak_sender = sender.downgrade();
        assert!(!idle.can_unload(&sender, TIMEOUT));
        drop(weak_sender);

        let request_sender = sender.clone();
        assert!(!idle.can_unload(&sender, TIMEOUT));
        request_sender.try_send(Request::Terminate).unwrap();
        drop(request_sender);
        assert!(!idle.can_unload(&sender, TIMEOUT));

        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(matches!(
            idle.poll_recv(&mut receiver, &mut cx),
            Poll::Ready(Some(Request::Terminate))
        ));
        assert!(!idle.can_unload(&sender, TIMEOUT));
    }

    #[test]
    fn waiting_for_an_agentic_tool_keeps_the_engine_active() {
        let idle = Arc::new(EngineIdle::default());
        let (sender, _receiver) = tokio::sync::mpsc::channel(1);
        let _engine_sender = sender.clone();
        let run = idle.start_agentic_run();
        idle.park(Instant::now() - TIMEOUT);
        assert!(!idle.can_unload(&sender, TIMEOUT));
        drop(run);
        assert!(!idle.can_unload(&sender, TIMEOUT));
        assert!(idle.can_unload(&sender, Duration::ZERO));
    }
}
