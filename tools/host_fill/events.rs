// Test adapter for the already built Penguin library. The original core owns scheduling and execution.
use npu_model_rs::{
    configs::{self, HardwareConfig, Selected},
    hardware::{
        core::{Core, Interlocks, Run, Stop},
        dram::splitmix64,
        exu::{FunctionalModel, Memory},
    },
    isa::{
        Instruction, XReg,
        arch_state::{Fault, HaltCause},
        numerics,
    },
    stats::Stats,
};
use std::{
    fmt::Write as _,
    io::{Read, Write},
};
use tch::{Kind, Tensor};
type State = <Selected as HardwareConfig>::State;
include!("cli_helpers.rs");

struct Service {
    inner: State,
    mailbox: usize,
    count: usize,
    dma: usize,
}
impl FunctionalModel for Service {
    fn xreg(&self, r: XReg) -> u32 {
        self.inner.xreg(r)
    }
    fn dma_base(&self) -> u32 {
        self.inner.dma_base()
    }
    fn bus(&self, a: u64, n: u64) -> (Memory, u64) {
        self.inner.bus(a, n)
    }
    fn pc(&self) -> u32 {
        self.inner.pc()
    }
    fn set_pc(&mut self, pc: u32) {
        self.inner.set_pc(pc)
    }
    fn fetch(&mut self) -> Option<Instruction> {
        self.inner.fetch()
    }
    fn execute(&mut self, insn: &Instruction, pc: u32) -> Result<Option<u32>, Fault> {
        let target = self.inner.execute(insn, pc)?;
        if matches!(
            insn,
            Instruction::DmaLoad { .. } | Instruction::DmaStore { .. }
        ) {
            self.dma += 1;
        }
        if matches!(insn, Instruction::Sw { .. }) && self.mailbox != 0 {
            let token =
                u32::from_le_bytes(self.inner.read_vmem(self.mailbox, 4)?.try_into().unwrap())
                    as usize;
            if token != self.count {
                assert_eq!(token, self.count + 1);
                self.count = token;
                let ready = self.mailbox + 60 + 4 * token;
                assert_eq!(self.inner.read_vmem(ready, 4)?, [0; 4]);
                println!(
                    "REQUEST {pc} {token} {} {}",
                    self.inner.read_xrf(2),
                    self.dma
                );
                std::io::stdout().flush().unwrap();
                let mut input = std::io::stdin().lock();
                let mut word = || {
                    let mut b = [0; 4];
                    input.read_exact(&mut b).unwrap();
                    u32::from_le_bytes(b)
                };
                let (offset, length, ack) = (word(), word(), word());
                let mut payload = vec![0; length as usize];
                input.read_exact(&mut payload).unwrap();
                self.inner.write_vmem(offset as usize, &payload)?;
                self.inner.write_vmem(ready, &ack.to_le_bytes())?;
            }
        }
        Ok(target)
    }
}
fn main() {
    assert_eq!((configs::NAME, numerics::NAME), ("atlas", "rtl"));
    let mut args = std::env::args().skip(1);
    let mailbox: usize = args.next().unwrap().parse().unwrap();
    let name = args.next().unwrap();
    let mut cfg = Selected::core();
    let (mut dram, mut vmem, mut dumps) = (vec![], vec![], vec![]);
    let (mut log, mut result) = (None, None);
    let mut inner = Selected::state();
    while let Some(x) = args.next() {
        if x == "--interlocked" {
            cfg.interlocks = Interlocks::ALL;
            continue;
        }
        let v = args.next().unwrap();
        match x.as_str() {
            "--seed" => seed_registers(&mut inner, number(&v).unwrap()),
            "--max-cycles" => cfg.max_cycles = number(&v),
            "--json" => result = Some(v),
            "-o" => {
                cfg.trace = true;
                log = Some(v)
            }
            "--dram" => dram.push(preload(&v).unwrap()),
            "--vmem" => vmem.push(preload(&v).unwrap()),
            "--dump-dram" => dumps.push(dump(Memory::Dram, &v).unwrap()),
            "--dump-vmem" => dumps.push(dump(Memory::Vmem, &v).unwrap()),
            _ => panic!("unknown argument {x}"),
        }
    }
    preload_memory(&mut inner, &std::fs::read(&name).unwrap(), &dram, &vmem).unwrap();
    if mailbox != 0 {
        inner.write_vmem(mailbox, &[0; 4096]).unwrap();
    }
    let mut core = Core::new(
        cfg,
        Service {
            inner,
            mailbox,
            count: 0,
            dma: 0,
        },
    );
    let run = core.run();
    let stats = run.stats();
    let state = &core.state().inner;
    dump_memory(state, &dumps).unwrap();
    report(&stats, state);
    std::fs::write(
        result.unwrap(),
        json(&name, &run, &stats, state.read_pc(), 0.),
    )
    .unwrap();
    if let Some(path) = log {
        std::fs::write(path, npu_model_rs::hardware::trace::kanata(core.trace())).unwrap();
    }
}
