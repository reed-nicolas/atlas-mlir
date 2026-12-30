/* The generated caller runs unmodified. The device delays requests, fails a
 * launch, and checks the new payload after a reset and a fresh upload. */
#include "atlas_host.c"
#include "service.inc"
#include <assert.h>
#include <sys/mman.h>

static volatile uint32_t *const box = (void *)0x2017f000;
static unsigned status = 1, starts, reads, writes;

static void write32(void *context, uintptr_t at, uint32_t value) {
  if (at == ATLAS_CSR_BASE + ATLAS_CSR_EXEC_CONTROL) {
    assert(value == 1 && !box[0] && !box[16]);
    status = reads = 0;
    if (++starts == 3) box[0] = 1;
  } else {
    assert(at == ATLAS_IMEM_BASE && value == 0x73);
    ++writes;
  }
}

static uint32_t read32(void *context, uintptr_t at) {
  if (at == ATLAS_CSR_BASE + ATLAS_CSR_RETIRED) return 0;
  assert(at == ATLAS_CSR_BASE + ATLAS_CSR_STATUS);
  if (!status && ++reads == 2) {
    if (starts == 2) status = 3;
    if (starts == 3) {
      assert(box[16] == 1 && !memcmp((void *)0x20000000, (void *)0x90000000, 16384));
      status = 5;
    }
  }
  return status;
}

static int reset_and_drain(void *context) {
  status = 1;
  box[0] = box[16] = 1;  /* Old VMEM survives a device reset. */
  return 0;
}

int main(void) {
  for (uintptr_t p = 0x20000000; p <= 0x90000000; p += 0x70000000)
    assert(mmap((void *)p, 0x180000, PROT_READ | PROT_WRITE,
                MAP_ANONYMOUS | MAP_PRIVATE | MAP_FIXED_NOREPLACE, -1, 0) == (void *)p);
  memset((void *)0x90000000, 0xa5, 16384);
  atlas_host h;
  atlas_host_buffer out = {0x90004000, 32, ATLAS_HOST_DEVICE_WRITE};
  const uint32_t program = 0x73;
  assert(!atlas_host_init(&h, (atlas_host_map){ATLAS_IMEM_BASE, ATLAS_CSR_BASE, 4},
                          (atlas_host_mmio){read32, write32, NULL}, (atlas_host_memory){.coherent = 1}));
  for (int attempt = 0; attempt < 2; ++attempt) {
    assert(!atlas_host_ensure_loaded(&h, &program, 1));
    assert(serve(&h, &out, 1, 4) == (attempt ? ATLAS_HOST_BAD_HALT : ATLAS_HOST_TIMEOUT));
    assert(reads == (attempt ? 2 : 4) && !box[16]);
    assert(h.quarantined && h.active && h.active_buffers == &out);
    status = 5;
    assert(atlas_host_poll(&h) == ATLAS_HOST_BAD_HALT);
    assert(serve(&h, &out, 1, 4) == ATLAS_HOST_INVALID && !box[16]);
    assert(atlas_host_ensure_loaded(&h, &program, 1) == ATLAS_HOST_BUSY);
    assert(!atlas_host_recover(&h, reset_and_drain, NULL));
  }
  assert(!atlas_host_ensure_loaded(&h, &program, 1));
  assert(!serve(&h, &out, 1, 4));
  assert(!h.active && !h.quarantined && starts == 3 && writes == 3);
}
